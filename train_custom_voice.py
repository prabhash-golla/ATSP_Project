import os

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


CUSTOM_CSV = "dataset_labels.csv"
MODEL_DIR = "custom_models"


os.makedirs(MODEL_DIR, exist_ok=True)


def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, sr=16000)
        mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        return np.mean(mfcc.T, axis=0)
    except Exception as exc:
        print(f"Skipping {file_path}: {exc}")
        return None


def main():
    if not os.path.exists(CUSTOM_CSV):
        raise FileNotFoundError(f"Missing custom CSV: {CUSTOM_CSV}")

    df = pd.read_csv(CUSTOM_CSV)
    required = ["filepath", "gender", "sentiment", "age"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"dataset_labels.csv missing columns: {missing}")

    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df = df.dropna(subset=["filepath", "gender", "sentiment", "age"]).copy()

    features = []
    keep = []
    for idx, row in df.iterrows():
        vec = extract_features(row["filepath"])
        if vec is not None:
            features.append(vec)
            keep.append(idx)

    if not features:
        raise RuntimeError("No valid features extracted from custom voice data")

    df = df.loc[keep].reset_index(drop=True)
    X = np.array(features)

    age_model = RandomForestRegressor(n_estimators=250, random_state=42)
    age_model.fit(X, df["age"].values)

    gender_model = RandomForestClassifier(n_estimators=250, random_state=42)
    gender_model.fit(X, df["gender"].values)

    sentiment_model = RandomForestClassifier(n_estimators=250, random_state=42)
    sentiment_model.fit(X, df["sentiment"].values)

    joblib.dump(age_model, os.path.join(MODEL_DIR, "custom_age_model.joblib"))
    joblib.dump(gender_model, os.path.join(MODEL_DIR, "custom_gender_model.joblib"))
    joblib.dump(sentiment_model, os.path.join(MODEL_DIR, "custom_sentiment_model.joblib"))

    print("Custom-only models saved to custom_models/")


if __name__ == "__main__":
    main()
