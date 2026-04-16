import librosa
import soundfile as sf
import numpy as np


def split_sitar_bansuri(input_file, sitar_out, bansuri_out):

    y, sr = librosa.load(input_file, sr=None)

    # Harmonic / Percussive separation
    harmonic, percussive = librosa.effects.hpss(y)

    # Sitar → harmonic part
    sitar_audio = harmonic

    # Bansuri → subtract harmonic to get breath/noise components
    bansuri_audio = y - harmonic

    # Optional smoothing
    sitar_audio = librosa.util.normalize(sitar_audio)
    bansuri_audio = librosa.util.normalize(bansuri_audio)

    sf.write(sitar_out, sitar_audio, sr)
    sf.write(bansuri_out, bansuri_audio, sr)