import numpy as np
import librosa
import os
import joblib
from Backend.Detection.embedding_extractor import extract_embedding

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "instrument_classifier.pkl"
)

print("Loading classifier from:", MODEL_PATH)

classifier = joblib.load(MODEL_PATH)

print("Classifier feature count:", classifier.n_features_in_)

# Use classifier class order
LABELS = [str(c) for c in classifier.classes_]


THRESHOLD = 0.30

def detect_instruments(file_path):

    features = extract_embedding(file_path)

    features = np.array(features)

    # Convert to 1D vector

    features = features.flatten()

    # Ensure correct size for classifier

    features = features[:2074]

    probs = classifier.predict_proba([features])[0]

    labels = classifier.classes_

    detected = []

    confidence = {}

    for i,label in enumerate(labels):

        confidence[label] = float(probs[i])

        if probs[i] > THRESHOLD:
            detected.append(label)

    return detected, confidence