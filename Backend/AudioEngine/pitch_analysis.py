# SwarX Pitch Analysis Engine
# Location: Backend/AudioEngine/dsp/pitch_analysis.py

import librosa
import numpy as np


SWARA_RATIOS = {
    "Sa": 1.0,
    "Komal Re": 16/15,
    "Re": 9/8,
    "Komal Ga": 6/5,
    "Ga": 5/4,
    "Ma": 4/3,
    "Tivra Ma": 45/32,
    "Pa": 3/2,
    "Komal Dha": 8/5,
    "Dha": 5/3,
    "Komal Ni": 9/5,
    "Ni": 15/8
}


def extract_pitch(file_path):

    y, sr = librosa.load(file_path, sr=16000)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)

    pitch_values = []

    for i in range(pitches.shape[1]):
        index = magnitudes[:, i].argmax()
        pitch = pitches[index, i]
        if pitch > 0:
            pitch_values.append(pitch)

    pitch_values = np.array(pitch_values)
    pitch_values = pitch_values[(pitch_values > 50) & (pitch_values < 2000)]

    if len(pitch_values) == 0:
        return None

    return pitch_values


def detect_tonic(pitch_values):

    if pitch_values is None or len(pitch_values) == 0:
        return 0

    hist, bin_edges = np.histogram(pitch_values, bins=50)
    max_bin = np.argmax(hist)
    tonic = (bin_edges[max_bin] + bin_edges[max_bin + 1]) / 2

    return tonic


def compute_swara_distribution(pitches, tonic):

    if tonic == 0 or pitches is None or len(pitches) == 0:
        return {"Sa": 0, "Re": 0, "Ga": 0, "Ma": 0, "Pa": 0, "Dha": 0, "Ni": 0}

    swara_bins = {
        "Sa": 0, "Re": 0, "Ga": 0, "Ma": 0,
        "Pa": 0, "Dha": 0, "Ni": 0
    }

    for p in pitches:
        ratio = p / tonic
        semitone = int(round(12 * np.log2(ratio))) % 12

        if semitone == 0:
            swara_bins["Sa"] += 1
        elif semitone in [1, 2]:
            swara_bins["Re"] += 1
        elif semitone in [3, 4]:
            swara_bins["Ga"] += 1
        elif semitone == 5:
            swara_bins["Ma"] += 1
        elif semitone == 7:
            swara_bins["Pa"] += 1
        elif semitone in [8, 9]:
            swara_bins["Dha"] += 1
        elif semitone in [10, 11]:
            swara_bins["Ni"] += 1

    total = sum(swara_bins.values())

    if total == 0:
        return swara_bins

    for k in swara_bins:
        swara_bins[k] = round((swara_bins[k] / total) * 100, 2)

    return swara_bins


# Single clean definition of analyze_pitch
def analyze_pitch(file_path):

    pitch_values = extract_pitch(file_path)

    if pitch_values is None:
        return {
            "tonic": 0,
            "swara_distribution": {"Sa": 0, "Re": 0, "Ga": 0, "Ma": 0, "Pa": 0, "Dha": 0, "Ni": 0}
        }

    tonic = detect_tonic(pitch_values)
    swara_distribution = compute_swara_distribution(pitch_values, tonic)

    return {
        "tonic": float(tonic),
        "swara_distribution": swara_distribution
    }
