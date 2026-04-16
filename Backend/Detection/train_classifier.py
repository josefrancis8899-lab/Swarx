import os
import numpy as np
import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import shuffle
import joblib

from Backend.Detection.embedding_extractor import extract_embedding


DATA_PATH = r"D:\SwarX\Data"

X = []
y = []

print("Extracting embeddings...\n")

for instrument in ["Tabla", "Sitar", "Bansuri"]:

    folder = os.path.join(DATA_PATH, instrument)

    print("Processing instrument:", instrument)

    for file in os.listdir(folder):

        if not file.endswith(".wav"):
            continue

        path = os.path.join(folder, file)

        print("Processing:", path)

        embeddings = extract_embedding(path)

        if embeddings is None:
            continue

        emb = embeddings[0]

        X.append(emb)
        y.append(instrument)


X = np.array(X)

print("\nTotal training samples:", len(X))

# Shuffle dataset
X, y = shuffle(X, y, random_state=42)

print("\nTraining classifier...")

clf = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

clf.fit(X, y)

model_path = r"D:\SwarX\Backend\Detection\instrument_classifier.pkl"

joblib.dump(clf, model_path)

print("\nClassifier saved at:", model_path)