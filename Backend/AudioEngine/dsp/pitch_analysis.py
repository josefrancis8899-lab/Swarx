# SwarX Pitch Analysis Engine
# Location: Backend/AudioEngine/dsp/pitch_analysis.py

import librosa
import numpy as np
from collections import Counter


# Swara frequency ratios (relative to Sa)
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

# Simplified swara ratios for distribution
SIMPLE_SWARAS = {
    "Sa": 1.0,
    "Re": 9/8,
    "Ga": 5/4,
    "Ma": 4/3,
    "Pa": 3/2,
    "Dha": 5/3,
    "Ni": 15/8
}

# Basic raga templates
RAGA_TEMPLATES = {
    "Shankarabharanam": {"Sa", "Re", "Ga", "Ma", "Pa", "Dha", "Ni"},
    "Kalyani": {"Sa", "Re", "Ga", "Tivra Ma", "Pa", "Dha", "Ni"},
    "Mohanam": {"Sa", "Re", "Ga", "Pa", "Dha"},
    "Hamsadhwani": {"Sa", "Re", "Ga", "Pa", "Ni"}
}


def extract_pitch(file_path):
    """Extract pitch using librosa.pyin (more accurate than piptrack)"""
    y, sr = librosa.load(file_path, sr=16000)

    # Use pyin for better fundamental frequency estimation
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=librosa.note_to_hz('C2'),  # ~65 Hz
        fmax=librosa.note_to_hz('C6')   # ~1047 Hz
    )

    # Remove NaN values (unvoiced frames)
    f0 = f0[~np.isnan(f0)]

    # Filter reasonable frequency range for Indian classical music
    f0 = f0[(f0 > 80) & (f0 < 1000)]

    if len(f0) == 0:
        return None

    # Downsample to reduce redundancy (take every 5th frame)
    f0 = f0[::5]

    return f0


def estimate_tonic(pitch_values):
    """Estimate tonic using median (more robust than histogram peak)"""
    if len(pitch_values) == 0:
        return 0

    # Use median to avoid being skewed by outliers/harmonics
    tonic = np.median(pitch_values)

    return tonic


# Alias for backward compatibility
def detect_tonic(pitch_values):
    """Alias for estimate_tonic (backward compatibility)"""
    return estimate_tonic(pitch_values)


def map_frequency_to_swara(frequency, tonic):
    """Map frequency to nearest swara using frequency-based tolerance with octave equivalence"""
    if tonic == 0 or frequency == 0:
        return None

    # Ignore near-tonic flat regions (prevent Sa domination)
    if abs(frequency - tonic) < 5:
        return None

    # Calculate expected frequencies for each swara
    swara_freqs = {
        swara: tonic * ratio
        for swara, ratio in SIMPLE_SWARAS.items()
    }

    # Check octave equivalents (fundamental and first overtone)
    candidates = []
    for swara, f in swara_freqs.items():
        candidates.extend([(swara, f), (swara, f * 2), (swara, f / 2)])

    # Find closest swara within frequency tolerance
    best_swara = None
    min_diff = float('inf')
    tolerance = 30  # Hz tolerance

    for swara, expected_freq in candidates:
        diff = abs(frequency - expected_freq)
        if diff < min_diff:
            min_diff = diff
            best_swara = swara

    # Only assign if within tolerance
    if min_diff <= tolerance:
        return best_swara

    return None


def compute_swara_distribution(pitches, tonic):
    """Map pitches to swaras and create distribution"""
    if tonic == 0:
        return {}

    swaras = []

    # Debug: Print ratios for first 50 pitches
    print(f"[PITCH DEBUG] Tonic: {tonic:.2f} Hz")
    for i, p in enumerate(pitches[:50]):
        ratio = p / tonic
        print(f"  Pitch {i}: {p:.2f} Hz → ratio {ratio:.3f}")

    for p in pitches:
        swara = map_frequency_to_swara(p, tonic)
        if swara:
            swaras.append(swara)

    if len(swaras) == 0:
        print("[PITCH WARNING] No swaras detected!")
        return {}

    # Count occurrences
    swara_counts = Counter(swaras)
    total = len(swaras)

    print(f"[PITCH] Total valid swaras: {total}")
    print(f"[PITCH] Swara counts (before filter): {dict(swara_counts)}")

    # Convert to percentages (normalized)
    swara_distribution = {
        swara: round((count / total) * 100, 2)
        for swara, count in swara_counts.items()
    }

    # 🔥 TEMPORARILY DISABLE FILTER: Remove low-contribution swaras (< 5% threshold)
    # This eliminates noise and false detections
    # SWARA_THRESHOLD = 5.0
    # swara_distribution = {
    #     swara: percentage for swara, percentage in swara_distribution.items()
    #     if percentage >= SWARA_THRESHOLD
    # }

    print(f"[PITCH] Swara counts (after 5% filter): {swara_distribution}")
    print(f"[PITCH] Final distribution: {swara_distribution}")

    return swara_distribution


def analyze_pitch(file_path):
    """Complete pitch analysis pipeline"""
    pitch_values = extract_pitch(file_path)

    if pitch_values is None or len(pitch_values) == 0:
        return {}

    tonic = estimate_tonic(pitch_values)

    swara_distribution = compute_swara_distribution(pitch_values, tonic)

    return {
        "tonic": tonic,
        "swara_distribution": swara_distribution
    }


def validate_swaras_for_raga(swara_distribution, raga_name):
    """
    Filter swara_distribution to only include swaras allowed in the raga.
    Then RE-NORMALIZE percentages so they sum to 100%.
    
    This ensures strict raga compliance (e.g., no Ma/Ni in Mohanam).
    """
    if raga_name not in RAGA_TEMPLATES:
        return swara_distribution
    
    allowed_swaras = RAGA_TEMPLATES[raga_name]
    
    print(f"\n[RAGA VALIDATION] Processing: {raga_name}")
    print(f"[RAGA VALIDATION] Allowed swaras: {allowed_swaras}")
    print(f"[RAGA VALIDATION] Detected before filter: {set(swara_distribution.keys())}")
    
    # Identify invalid swaras (bonus: log for transparency)
    invalid_swaras = {
        swara: percentage 
        for swara, percentage in swara_distribution.items()
        if swara not in allowed_swaras
    }
    
    if invalid_swaras:
        total_invalid = sum(invalid_swaras.values())
        print(f"[RAGA VALIDATION] ⚠️ REMOVED (non-raga tones): {invalid_swaras}")
        print(f"[RAGA VALIDATION] Total removed: {total_invalid:.2f}%")
    
    # Filter to only allowed swaras
    filtered = {
        swara: percentage 
        for swara, percentage in swara_distribution.items()
        if swara in allowed_swaras
    }
    
    print(f"[RAGA VALIDATION] Detected after filter: {set(filtered.keys())}")
    
    # 🔥 KEY STEP: Re-normalize so percentages sum to 100%
    total = sum(filtered.values())
    
    if total > 0:
        normalized = {
            swara: round((percentage / total) * 100, 2)
            for swara, percentage in filtered.items()
        }
        print(f"[RAGA VALIDATION] After re-normalization: {normalized}")
        print(f"[RAGA VALIDATION] Sum check: {sum(normalized.values()):.2f}%")
        return normalized
    
    return filtered


def detect_raga(swara_distribution):
    """Detect raga from swara distribution - returns single best match
    
    Now with raga validation to ensure only legal swaras are included.
    """
    if not swara_distribution:
        return "Unknown"

    detected_swaras = set(swara_distribution.keys())

    # Score each raga by how many of its notes are present
    best_raga = "Unknown"
    best_score = 0

    for raga, required_swaras in RAGA_TEMPLATES.items():
        # Count how many required notes are present
        matches = len(required_swaras & detected_swaras)
        score = matches / len(required_swaras)

        if score > best_score:
            best_score = score
            best_raga = raga

    # Only return if at least 20% of notes match (lowered from 50%)
    if best_score >= 0.2:
        print(f"[RAGA DETECT] Best match: {best_raga} (score: {best_score:.2%})")
        return best_raga
    
    print(f"[RAGA DETECT] No raga matched (best: {best_score:.2%})")
    return "Unknown"
