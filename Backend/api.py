from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, status
from starlette.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from datetime import datetime, timedelta
from jose import jwt, JWTError
import shutil
import os
import uvicorn
import uuid
import librosa
import numpy as np

from Backend.Separation.demucs_separator import separate_audio, split_sitar_bansuri_segments, OUTPUT_DIR as DEMUCS_OUTPUT_DIR
from Backend.Utils.logger import logger
from Backend.Detection.ml_detector import detect_instruments
from Backend.AudioEngine.dsp.pitch_analysis import analyze_pitch, detect_raga, validate_swaras_for_raga
from Backend.AudioEngine.dsp.stem_cleaner import enhance_tabla


app = FastAPI()

# ===============================
# CORS — Allow development from any origin
# ===============================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_FOLDER = "Uploads"
BASE_OUTPUT = DEMUCS_OUTPUT_DIR

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(BASE_OUTPUT, exist_ok=True)

app.mount("/Outputs", StaticFiles(directory="Outputs"), name="outputs")

# ===============================
# AUTH / JWT
# ===============================
SECRET_KEY = "swarx-secret-key-change-me"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 12

DEMO_USERS = {
    "demo@swarx.ai": {
        "email": "demo@swarx.ai",
        "password": "demo1234",
    }
}


class LoginRequest(BaseModel):
    email: str
    password: str


class RegisterRequest(BaseModel):
    email: str
    password: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


security = HTTPBearer(auto_error=False)


def create_access_token(subject: str) -> str:
    expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode = {"sub": subject, "exp": expire}
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
        )

    token = credentials.credentials

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email = payload.get("sub")

    except JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )

    if not email or email not in DEMO_USERS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )

    return DEMO_USERS[email]


@app.post("/login", response_model=Token)
async def login(data: LoginRequest):

    user = DEMO_USERS.get(data.email)

    if not user or user["password"] != data.password:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )

    access_token = create_access_token(subject=data.email)
    return Token(access_token=access_token)


@app.post("/register", response_model=Token)
async def register(data: RegisterRequest):

    if data.email in DEMO_USERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered",
        )

    DEMO_USERS[data.email] = {
        "email": data.email,
        "password": data.password
    }

    access_token = create_access_token(subject=data.email)
    return Token(access_token=access_token)


# ===============================
# AUDIO ANALYSIS
# ===============================
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):

    print("Shutil check:", shutil)  # Debug: confirm shutil is accessible

    unique_name = str(uuid.uuid4()) + "_" + file.filename
    file_path = os.path.join(UPLOAD_FOLDER, unique_name)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    tonic = 0.0  # default

    logger.info("========== SwarX Audio Analysis Started ==========")

    print("\n[1] Detecting instruments on full mix...")
    detected_instruments, confidence = detect_instruments(file_path)
    print("Detected Instruments:", detected_instruments)
    print("Confidence:", confidence)

    print("\n[2] Running Demucs separation...")
    track_name = separate_audio(file_path)
    stem_folder = os.path.join(DEMUCS_OUTPUT_DIR, "htdemucs", track_name)

    if not os.path.exists(stem_folder):
        return {"error": "Separation failed"}

    # Enhanced tabla processing: combine drums + high-freq from other
    drums_path = os.path.join(stem_folder, "drums.wav")
    other_path = os.path.join(stem_folder, "other.wav")
    cleaned_tabla_path = os.path.join(stem_folder, "cleaned_drums.wav")
    cleaned_melody_path = os.path.join(stem_folder, "cleaned_other.wav")
    if os.path.exists(drums_path) and os.path.exists(other_path):
        try:
            enhance_tabla(drums_path, other_path, cleaned_tabla_path, cleaned_melody_path)
            logger.info("Tabla and melody enhancement applied")
        except Exception as e:
            logger.error(f"Stem enhancement failed: {e}")
            # Fallback to raw stems if enhancement fails
            if os.path.exists(drums_path):
                shutil.copy2(drums_path, cleaned_tabla_path)
            if os.path.exists(other_path):
                shutil.copy2(other_path, cleaned_melody_path)

    melodic_instruments = ["Sitar", "Bansuri"]
    
    # 🔥 IMPROVED: Run pitch analysis if ANY melodic instrument detected (not confidence-based)
    run_pitch_analysis = any(
        inst in detected_instruments 
        for inst in melodic_instruments
    )
    
    # Still skip if tabla dominates (to avoid percussion-only tracks)
    tabla_confidence = confidence.get("Tabla", 0)
    if tabla_confidence > 0.7:  # Raised threshold to be more permissive
        run_pitch_analysis = False
        print(f"Tabla dominates ({tabla_confidence:.2%}). Skipping pitch analysis.")
    
    if not run_pitch_analysis:
        print("No melodic instruments detected or tabla dominates. Skipping pitch & raga analysis.")
        swara_distribution = {}
        raga = "Not Applicable"
        raga_confidence = 0.0

    else:
        print("Melodic instrument detected. Running pitch analysis on original audio.")

        # Check original audio energy

        y, sr = librosa.load(file_path, sr=16000, mono=True, duration=10)
        energy = np.mean(librosa.feature.rms(y=y))
        print(f"Original audio energy: {energy}")

        if energy > 0.01:
            print(f"Using original audio for pitch analysis: {file_path}")
            print("Before pitch analysis")
            pitch_data = analyze_pitch(file_path)
            print(f"Pitch analysis result: {pitch_data}")

            if pitch_data:
                swara_distribution = pitch_data.get("swara_distribution", {})
                tonic = float(pitch_data.get("tonic", 0.0) or 0.0)
            else:
                swara_distribution = {}
        else:
            print("Original audio energy too low. Skipping pitch.")
            swara_distribution = {}

        if swara_distribution and sum(swara_distribution.values()) > 0:
            raga = detect_raga(swara_distribution)
            
            # 🔥 VALIDATE: Filter swaras to only allowed ones for detected raga
            if raga != "Unknown":
                swara_distribution = validate_swaras_for_raga(swara_distribution, raga)
            
            # Set confidence based on whether raga was detected
            raga_confidence = 0.75 if raga != "Unknown" else 0.0
        else:
            raga = "Unknown"
            raga_confidence = 0.0

    if os.path.exists(file_path):
        os.remove(file_path)

    # 🔥 DEBUG: Final verification before sending to frontend
    print("\n[API DEBUG] ========== FINAL RESPONSE ==========")
    print(f"[API DEBUG] Detected Raga: {raga}")
    print(f"[API DEBUG] Swara Distribution (after raga filtering): {swara_distribution}")
    print(f"[API DEBUG] Contains Ma? {'Ma' in swara_distribution}")
    print(f"[API DEBUG] Contains Ni? {'Ni' in swara_distribution}")
    print("[API DEBUG] ==========================================\n")

    # Build stem download URLs for the UI audio players
    stems = {}
    # Use cleaned melody if available, otherwise raw other
    cleaned_melody_path = os.path.join(stem_folder, "cleaned_other.wav")
    if os.path.exists(cleaned_melody_path):
        stems["melody"] = f"/download/htdemucs/{track_name}/cleaned_other.wav"
    else:
        other_path = os.path.join(stem_folder, "other.wav")
        if os.path.exists(other_path):
            stems["melody"] = f"/download/htdemucs/{track_name}/other.wav"

    # Use enhanced tabla
    cleaned_tabla_path = os.path.join(stem_folder, "cleaned_drums.wav")
    if os.path.exists(cleaned_tabla_path):
        stems["tabla"] = f"/download/htdemucs/{track_name}/cleaned_drums.wav"
    else:
        # Fallback to raw drums
        drums_path = os.path.join(stem_folder, "drums.wav")
        if os.path.exists(drums_path):
            stems["tabla"] = f"/download/htdemucs/{track_name}/drums.wav"

    # Convert all numpy types to plain Python types for JSON serialization
    return {
        "detected_instruments": [str(i) for i in detected_instruments],
        "instrument_confidence": {str(k): float(v) for k, v in confidence.items()},
        "swara_distribution": {str(k): float(v) for k, v in swara_distribution.items()},
        "raga": str(raga),
        "raga_confidence": float(raga_confidence),
        "tonic": tonic,
        "stems": stems,
    }


# ===============================
# AUDIO SEPARATION (Demucs)
# ===============================
@app.post("/separate")
async def separate(file: UploadFile = File(...), user=Depends(get_current_user)):

    unique_name = str(uuid.uuid4()) + "_" + file.filename
    file_path = os.path.join(UPLOAD_FOLDER, unique_name)

    with open(file_path, "wb") as f:
        f.write(await file.read())

    logger.info("[Demucs] Separating audio...")
    track = separate_audio(file_path)
    logger.info(f"[Demucs] Separation complete. Track folder: {track}")

    other_path = os.path.join(BASE_OUTPUT, "htdemucs", track, "other.wav")

    if os.path.exists(other_path):
        split_sitar_bansuri_segments(
            other_path,
            os.path.join(os.path.dirname(BASE_OUTPUT), "sitar.wav"),
            os.path.join(os.path.dirname(BASE_OUTPUT), "bansuri.wav")
        )

    stem_paths = {
        "drums": os.path.join(BASE_OUTPUT, "htdemucs", track, "drums.wav"),
        "other": os.path.join(BASE_OUTPUT, "htdemucs", track, "other.wav"),
        "vocals": os.path.join(BASE_OUTPUT, "htdemucs", track, "vocals.wav"),
    }

    instrument_stems = {"tabla": None, "sitar": None, "bansuri": None}

    for name, path in stem_paths.items():

        if not os.path.exists(path):
            continue

        detected, conf = detect_instruments(path)
        sorted_conf = sorted(conf.items(), key=lambda x: x[1], reverse=True)
        best_inst, best_score = sorted_conf[0]
        second_inst, second_score = sorted_conf[1]

        if abs(best_score - second_score) < 0.1:
            if best_inst == "Sitar" and instrument_stems["sitar"] is None:
                instrument_stems["sitar"] = f"/download/htdemucs/{track}/{name}.wav"
            if second_inst == "Bansuri" and instrument_stems["bansuri"] is None:
                instrument_stems["bansuri"] = f"/download/htdemucs/{track}/{name}.wav"
        else:
            if best_inst == "Tabla" and instrument_stems["tabla"] is None:
                instrument_stems["tabla"] = f"/download/htdemucs/{track}/{name}.wav"
            elif best_inst == "Sitar" and instrument_stems["sitar"] is None:
                instrument_stems["sitar"] = f"/download/htdemucs/{track}/{name}.wav"
            elif best_inst == "Bansuri" and instrument_stems["bansuri"] is None:
                instrument_stems["bansuri"] = f"/download/htdemucs/{track}/{name}.wav"

    return {"track": track, "stems": instrument_stems}


# ===============================
# DOWNLOAD STEM
# ===============================
@app.get("/download/{model}/{track}/{stem}")
def download_stem(model: str, track: str, stem: str):

    file_path = os.path.join(BASE_OUTPUT, model, track, stem)
    logger.info(f"Download request: {file_path}")

    if not os.path.exists(file_path):
        logger.error(f"File not found: {file_path}")
        return {"error": "File not found"}

    return FileResponse(path=file_path, media_type="audio/wav", filename=stem)


# ===============================
# HEALTH CHECK
# ===============================
@app.get("/health")
def health():
    return {"status": "SwarX API running"}


# ===============================
# RUN SERVER
# ===============================
if __name__ == "__main__":
    uvicorn.run("Backend.api:app", host="127.0.0.1", port=8000)
