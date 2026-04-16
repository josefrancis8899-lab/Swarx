import os
from typing import Dict, List

from Backend.Detection.ml_detector import detect_instruments
from Backend.AudioEngine.dsp.pitch_analysis import analyze_pitch
from Backend.AudioEngine.raga_engine import detect_raga
from Backend.Separation.demucs_separator import (
    separate_audio,
    OUTPUT_DIR as DEMUCS_OUTPUT_DIR,
)
from Backend.AudioEngine.dsp.stem_cleaner import (
    clean_tabla,
    clean_sitar,
    clean_bansuri,
)


MELODIC_INSTRUMENTS = {"Bansuri", "Sitar"}
PERCUSSIVE_INSTRUMENTS = {"Tabla"}


def _average_distributions(dists: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """
    Average multiple swara distributions (per instrument) into one.
    """
    if not dists:
        return {}

    all_swaras = set()
    for distro in dists.values():
        all_swaras.update(distro.keys())

    n = len(dists)
    averaged: Dict[str, float] = {}

    for sw in all_swaras:
        total = sum(dists[instr].get(sw, 0.0) for instr in dists)
        averaged[sw] = round(total / n, 3)

    return averaged

def map_instrument_stems(stem_dir, detected_instruments):
    """
    Map Demucs stems to SwarX instruments
    """

    stems = {}

    clean_dir = os.path.join(stem_dir, "cleaned")
    tabla_clean = os.path.join(clean_dir, "tabla.wav")
    sitar_clean = os.path.join(clean_dir, "sitar.wav")
    bansuri_clean = os.path.join(clean_dir, "bansuri.wav")

    if "Tabla" in detected_instruments and os.path.exists(tabla_clean):
        stems["tabla"] = tabla_clean

    if "Sitar" in detected_instruments and os.path.exists(sitar_clean):
        stems["sitar"] = sitar_clean

    if "Bansuri" in detected_instruments and os.path.exists(bansuri_clean):
        stems["bansuri"] = bansuri_clean

    return stems

def analyze_audio(file_path: str) -> Dict:
    """
    New analysis pipeline for SwarX.

    1. Detect instruments on the full mix.
    2. Run Demucs source separation.
    3. For each stem, detect instruments.
    4. For melodic instruments (Bansuri, Sitar), run pitch + swara analysis.
    5. Average melodic swara distributions and detect a single raga.
    """

    print("\n==============================")
    print("SwarX Audio Analysis Started")
    print("==============================")

    # -----------------------------
    # 1. Instrument detection on full mix
    # -----------------------------
    print("\n[1] Detecting instruments on full mix...")
    detected_mix, conf_mix = detect_instruments(file_path)
    detected_set = set(detected_mix)
    instrument_conf = dict(conf_mix)

    # -----------------------------
    # 2. Source separation (Demucs)
    # -----------------------------
    print("\n[2] Running Demucs separation...")
    track_name = separate_audio(file_path)
    # Get Demucs stem folder
    stem_dir = os.path.join(DEMUCS_OUTPUT_DIR, "htdemucs", track_name)

    # Create a folder for cleaned stems
    clean_dir = os.path.join(stem_dir, "cleaned")
    os.makedirs(clean_dir, exist_ok=True)

    # Clean stems for better instrument isolation
    drums = os.path.join(stem_dir, "drums.wav")
    other = os.path.join(stem_dir, "other.wav")
    vocals = os.path.join(stem_dir, "vocals.wav")

    tabla_clean = os.path.join(clean_dir, "tabla.wav")
    sitar_clean = os.path.join(clean_dir, "sitar.wav")
    bansuri_clean = os.path.join(clean_dir, "bansuri.wav")

    if os.path.exists(drums):
        clean_tabla(drums, tabla_clean)

    if os.path.exists(other):
        clean_sitar(other, sitar_clean)

    if os.path.exists(vocals):
        clean_bansuri(vocals, bansuri_clean)

    # Demucs output folder: Outputs/Separated/htdemucs/<track_name>/
    stems: List[str] = ["vocals.wav", "other.wav", "bass.wav", "drums.wav"]

    swara_analysis: Dict[str, Dict[str, float]] = {}
    melodic_tonics: List[float] = []

    # -----------------------------
    # 3. Instrument detection per stem
    # -----------------------------
    print("\n[3] Detecting instruments per stem & running melodic analysis...")
    for stem in stems:
        stem_path = os.path.join(stem_dir, stem)
        if not os.path.exists(stem_path):
            continue

        print(f"Analyzing stem: {stem_path}")

        stem_detected, stem_conf = detect_instruments(stem_path)
        detected_set.update(stem_detected)

        for k, v in stem_conf.items():
            instrument_conf[k] = max(instrument_conf.get(k, 0.0), v)

        # Identify main instrument in this stem (by confidence)
        if stem_detected:
            main_instr = stem_detected[0]
        else:
            main_instr = None

        # Only run pitch/swara analysis on melodic instruments
        if main_instr in MELODIC_INSTRUMENTS:
            print(f"Running pitch analysis for melodic instrument: {main_instr}")
            pitch_data = analyze_pitch(stem_path)
            tonic = float(pitch_data.get("tonic", 0.0) or 0.0)
            swaras = pitch_data.get("swara_distribution", {}) or {}

            if swaras:
                swara_analysis[main_instr] = swaras
            if tonic > 0:
                melodic_tonics.append(tonic)

    detected_instruments = sorted(detected_set)

    # Map SwarX instruments to stems
    instrument_stems = map_instrument_stems(stem_dir, detected_instruments)

    # -----------------------------
    # 4. Merge swaras & detect a single raga
    # -----------------------------
    print("\n[4] Computing final swara distribution and raga...")

    if not any(instr in MELODIC_INSTRUMENTS for instr in detected_instruments):
        # No melodic instruments detected → raga not applicable
        final_swaras: Dict[str, float] = {}
        raga = "Not Applicable"
        confidence = 0.0
    else:
        final_swaras = _average_distributions(swara_analysis)
        if not final_swaras:
            raga = "Unknown"
            confidence = 0.0
        else:
            raga = detect_raga(final_swaras)
            confidence = 0.8

    print("Detected instruments:", detected_instruments)
    print("Melodic swara analysis:", swara_analysis)
    print("Final swara distribution:", final_swaras)
    print("Detected raga:", raga)
    print("Confidence:", confidence)

    print("\n==============================")
    print("SwarX Analysis Complete")
    print("==============================")

    return {
        "detected_instruments": detected_instruments,
        "instrument_confidence": instrument_conf,
        "swara_analysis": swara_analysis,
        "swara_distribution": final_swaras,
        "raga": raga,
        "confidence": float(confidence),
        "separated_stems": instrument_stems,
    }
