import os
import subprocess
import sys
import librosa
import soundfile as sf
import numpy as np
import tempfile
from Backend.Utils.logger import logger
from Backend.Detection.ml_detector import detect_instruments
from Backend.Separation.sitar_bansuri_split import split_sitar_bansuri

# Project root
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

# Correct output directory
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "Outputs", "Separated")


def separate_audio(input_file):

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("Demucs separation started")
    logger.info(f"Input file: {input_file}")

    command = [
        sys.executable,   # IMPORTANT: use current Python interpreter
        "-m",
        "demucs",
        "-n",
        "htdemucs",
        "-o",
        OUTPUT_DIR,
        input_file
    ]

    logger.info(f"Running command: {' '.join(command)}")

    subprocess.run(command, check=True)

    track_name = os.path.splitext(os.path.basename(input_file))[0]

    logger.info(f"Demucs output track: {track_name}")

    other_path = os.path.join(OUTPUT_DIR, "htdemucs", track_name, "other.wav")

    sitar_path = os.path.join(PROJECT_ROOT, "Outputs", "sitar.wav")
    bansuri_path = os.path.join(PROJECT_ROOT, "Outputs", "bansuri.wav")

    split_sitar_bansuri(
        other_path,
        sitar_path,
        bansuri_path
    )

    return track_name


def split_sitar_bansuri(other_path, sitar_out, bansuri_out):

    y, sr = librosa.load(other_path, sr=None)

    segment_len = int(sr * 1.0)  # 1 second

    sitar_segments = []
    bansuri_segments = []

    for start in range(0, len(y), segment_len):

        segment = y[start:start+segment_len]

        if len(segment) < segment_len:
            break

        # save temporary segment
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        sf.write(tmp.name, segment, sr)

        instruments, _ = detect_instruments(tmp.name)

        # os.unlink(tmp.name)  # temp file cleanup disabled for reliability

        if "Sitar" in instruments:
            sitar_segments.append(segment)
            bansuri_segments.append(np.zeros_like(segment))

        elif "Bansuri" in instruments:
            bansuri_segments.append(segment)
            sitar_segments.append(np.zeros_like(segment))

        else:
            sitar_segments.append(np.zeros_like(segment))
            bansuri_segments.append(np.zeros_like(segment))

    sitar_audio = np.concatenate(sitar_segments)
    bansuri_audio = np.concatenate(bansuri_segments)

    sf.write(sitar_out, sitar_audio, sr)
    sf.write(bansuri_out, bansuri_audio, sr)


def split_sitar_bansuri_segments(input_file, sitar_out, bansuri_out):

    y, sr = librosa.load(input_file, sr=None)

    segment_duration = 1.0
    segment_samples = int(sr * segment_duration)

    sitar_audio = []
    bansuri_audio = []

    for start in range(0, len(y), segment_samples):

        segment = y[start:start+segment_samples]

        if len(segment) < segment_samples:
            continue

        temp_file = "temp_segment.wav"
        sf.write(temp_file, segment, sr)

        instruments, conf = detect_instruments(temp_file)

        if "Sitar" in instruments:
            sitar_audio.append(segment)
            bansuri_audio.append(np.zeros_like(segment))

        elif "Bansuri" in instruments:
            bansuri_audio.append(segment)
            sitar_audio.append(np.zeros_like(segment))

        else:
            sitar_audio.append(np.zeros_like(segment))
            bansuri_audio.append(np.zeros_like(segment))

    sitar_audio = np.concatenate(sitar_audio)
    bansuri_audio = np.concatenate(bansuri_audio)

    sf.write(sitar_out, sitar_audio, sr)
    sf.write(bansuri_out, bansuri_audio, sr)