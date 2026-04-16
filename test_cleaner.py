#!/usr/bin/env python3
"""
Test stem cleaner
"""

import sys
import os

# Add Backend to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'Backend'))

from Backend.AudioEngine.dsp.stem_cleaner import clean_tabla

# Test on a drums.wav
input_file = "Outputs/Separated/htdemucs/fe036abd-61e2-4c95-83c8-9848cf727754_dee12735-ffd5-4c05-966e-3beeb089e87d_test/drums.wav"
output_file = "Outputs/Separated/htdemucs/fe036abd-61e2-4c95-83c8-9848cf727754_dee12735-ffd5-4c05-966e-3beeb089e87d_test/cleaned_drums.wav"

if os.path.exists(input_file):
    print(f"Cleaning {input_file} to {output_file}")
    try:
        clean_tabla(input_file, output_file)
        print("Cleaning successful")
        if os.path.exists(output_file):
            print("Output file created")
        else:
            print("Output file not created")
    except Exception as e:
        print(f"Cleaning failed: {e}")
else:
    print(f"Input file not found: {input_file}")