import librosa
import numpy as np
import tensorflow_hub as hub
import joblib

print("Loading instrument classifier...")

yamnet = hub.load("https://tfhub.dev/google/yamnet/1")

model = joblib.load("Backend/Detection/instrument_classifier.pkl")


def detect_instruments(audio_path):

    audio, sr = librosa.load(audio_path, sr=16000)

    scores, embeddings, spectrogram = yamnet(audio)

    embedding = np.mean(embeddings.numpy(), axis=0)

    probs = model.predict_proba([embedding])[0]

    labels = model.classes_

    result = {}

    detected = []

    for label, p in zip(labels, probs):

        result[label] = float(p)

        if p > 0.25:
            detected.append(label)

    return detected, result