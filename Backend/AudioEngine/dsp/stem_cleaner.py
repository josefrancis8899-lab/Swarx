import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter


def gentle_lowpass(audio, sr, cutoff=8000):
    """
    Very soft low-pass filter to remove metallic shimmer (6kHz-12kHz)
    Order=2 ensures gentle smoothing without damaging attack
    """
    nyquist = 0.5 * sr
    normal_cutoff = cutoff / nyquist
    
    b, a = butter(2, normal_cutoff, btype='low', analog=False)
    return lfilter(b, a, audio)


def safe_normalize(audio):
    """
    Light normalization that prevents clipping while preserving headroom
    Keeps output at 0.9 of max to prevent distortion
    """
    peak = np.max(np.abs(audio))
    if peak > 0:
        return audio / (peak + 1e-6) * 0.9
    return audio


def apply_fade(audio, sr, fade_duration=0.01):
    """
    Tiny fade-in/out to remove click/pop artifacts at edges
    Default 10ms fade is imperceptible but removes edge artifacts
    """
    fade_samples = int(sr * fade_duration)
    
    fade_in = np.linspace(0, 1, fade_samples)
    fade_out = np.linspace(1, 0, fade_samples)
    
    audio[:fade_samples] *= fade_in
    audio[-fade_samples:] *= fade_out
    
    return audio


def clean_tabla(input_path, output_path):
    """
    Ultra-safe tabla cleaning using 3-step "Do No Harm" approach:
    1. Gentle high-frequency smoothing (removes metallic shimmer)
    2. Safe normalization (prevents clipping)
    3. Fade in/out (removes edge artifacts)
    """
    y, sr = librosa.load(input_path, sr=None)

    # Step 1: Gentle high-frequency smoothing
    y = gentle_lowpass(y, sr, cutoff=8000)
    
    # Step 2: Light normalization
    y = safe_normalize(y)
    
    # Step 3: Tiny fade-in/out
    y = apply_fade(y, sr)

    sf.write(output_path, y, sr)


def enhance_tabla(drums_path, other_path, tabla_output_path, melody_output_path=None):
    """
    Enhance tabla and optionally clean melody using HPSS separation
    """
    import scipy.signal as signal

    # Load stems
    drums, sr = librosa.load(drums_path, sr=16000)
    other, _ = librosa.load(other_path, sr=16000)

    # HPSS: split other into harmonic and percussive
    harmonic, percussive = librosa.effects.hpss(other, margin=(1.0, 5.0))

    # Build enhanced tabla: drums bass + percussive highs
    tabla_enhanced = drums + 0.7 * percussive

    # Normalize and fade
    tabla_enhanced = safe_normalize(tabla_enhanced)
    tabla_enhanced = apply_fade(tabla_enhanced, sr)

    sf.write(tabla_output_path, tabla_enhanced, sr)

    # Optionally save cleaned melody (harmonic only)
    if melody_output_path:
        melody_cleaned = safe_normalize(harmonic)
        melody_cleaned = apply_fade(melody_cleaned, sr)
        sf.write(melody_output_path, melody_cleaned, sr)


def clean_sitar(stem_path, out_path):
    """
    Improve sitar by keeping harmonic component
    """

    y, sr = librosa.load(stem_path, sr=None)

    y_harm, y_perc = librosa.effects.hpss(y)

    cleaned = y_harm

    sf.write(out_path, cleaned, sr)


def clean_bansuri(stem_path, out_path):
    """
    Improve bansuri by bandpass filtering
    """

    y, sr = librosa.load(stem_path, sr=None)

    # Bansuri range roughly 500–4000 Hz
    y_filtered = librosa.effects.preemphasis(y)

    sf.write(out_path, y_filtered, sr)