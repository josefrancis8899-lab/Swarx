import tensorflow_hub as hub
import librosa
import numpy as np

print("[YAMNet] Loading model...")

# Load model only once globally
yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")

print("[YAMNet] Model loaded.")


def extract_embeddings(audio_path):

    # Load audio
    y, sr = librosa.load(audio_path, sr=16000)

    # Convert to float32
    waveform = y.astype(np.float32)

    # Run YAMNet
    scores, embeddings, spectrogram = yamnet_model(waveform)

    # Convert to numpy
    embeddings = embeddings.numpy()

    return embeddings