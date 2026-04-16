#!/usr/bin/env python3
"""
Test script for pitch analysis
"""

import sys
import os
import numpy as np

# Add Backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'Backend'))

from Backend.AudioEngine.dsp.pitch_analysis import extract_pitch, analyze_pitch

def test_pitch():
    # Use a sample separated file
    test_file = "Outputs/Separated/htdemucs/9fed13ed-7b7c-4d67-ac87-16df4b953747_Sitar_40/other.wav"

    if not os.path.exists(test_file):
        print(f"Test file not found: {test_file}")
        return

    print(f"Testing pitch extraction on: {test_file}")

    # Load and check audio
    import librosa
    y, sr = librosa.load(test_file, sr=16000)
    rms = np.mean(np.abs(y))
    print(f"Audio RMS: {rms}")

    if rms < 0.001:
        print("WARNING: Audio is very quiet!")

    # Test extract_pitch
    print("\n--- Testing extract_pitch ---")
    pitches = extract_pitch(test_file)

    if pitches is None:
        print("extract_pitch returned None")
        return

    print(f"Extracted {len(pitches)} pitch values")
    print(f"First 10 pitches: {pitches[:10]}")
    print(f"NaN count: {np.isnan(pitches).sum()}")
    print(f"Valid pitches range: {np.min(pitches):.2f} - {np.max(pitches):.2f} Hz")

    # Test analyze_pitch
    print("\n--- Testing analyze_pitch ---")
    result = analyze_pitch(test_file)

    print(f"analyze_pitch result: {result}")

if __name__ == "__main__":
    test_pitch()