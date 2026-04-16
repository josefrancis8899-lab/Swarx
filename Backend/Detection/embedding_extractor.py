import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import tensorflow as tf
import tensorflow_hub as hub
import librosa
import numpy as np

print("[YAMNet] Loading model...")
yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")
print("[YAMNet] Model loaded.")


def extract_embedding(file_path):

    y, sr = librosa.load(file_path, sr=16000)

    # YAMNet embeddings
    scores, embeddings, spectrogram = yamnet_model(y)

    emb = embeddings.numpy()

    emb_mean = np.mean(emb, axis=0)
    emb_std = np.std(emb, axis=0)

    yamnet_features = np.concatenate([emb_mean, emb_std])

    # MFCC features
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    mfcc_features = np.concatenate([mfcc_mean, mfcc_std])

    # Final feature vector
    features = np.concatenate([yamnet_features, mfcc_features])

    return features.reshape(1, -1)