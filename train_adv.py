import argparse
import json
import os
from collections import Counter

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split


RANDOM_STATE = 42
MODEL_DIR = "advanced_models"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Train gender + sentiment models from multiple datasets. "
            "Use --custom-weight > 1.0 to emphasize your collected Indian-accent voices."
        )
    )
    parser.add_argument(
        "--csvs",
        nargs="+",
        default=["ravdess_labels.csv", "dataset_labels.csv"],
        help="List of label CSV files to combine.",
    )
    parser.add_argument(
        "--custom-csv",
        default="dataset_labels.csv",
        help="CSV path for your custom recordings.",
    )
    parser.add_argument(
        "--custom-weight",
        type=float,
        default=4.0,
        help="Sample weight multiplier for rows coming from custom-csv.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Holdout split size used for reporting metrics.",
    )
    parser.add_argument(
        "--tune-sentiment",
        action="store_true",
        help="Run hyperparameter search for sentiment model.",
    )
    parser.add_argument(
        "--tune-iterations",
        type=int,
        default=12,
        help="Number of random search trials for sentiment tuning.",
    )
    return parser.parse_args()


def normalize_gender(value):
    text = str(value).strip().lower()
    if text in {"m", "male", "man", "boy"}:
        return "Male"
    if text in {"f", "female", "woman", "girl"}:
        return "Female"
    return str(value).strip().title()


def normalize_sentiment(value):
    text = str(value).strip().lower()
    mapping = {
        "neutral": "Neutral",
        "calm": "Calm",
        "happy": "Happy",
        "sad": "Sad",
        "angry": "Angry",
        "fearful": "Fearful",
        "fear": "Fearful",
        "disgust": "Disgust",
        "surprised": "Surprised",
        "surprise": "Surprised",
    }
    return mapping.get(text, str(value).strip().title())


def extract_features(file_path):
    """Extract robust acoustic descriptors that work with small/medium datasets."""
    try:
        audio, sr = librosa.load(file_path, sr=16000)
        if len(audio) < sr:
            return None

        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        delta = librosa.feature.delta(mfcc)
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        spectral_contrast = librosa.feature.spectral_contrast(y=audio, sr=sr)

        feature_vector = np.hstack(
            [
                np.mean(mfcc, axis=1),
                np.std(mfcc, axis=1),
                np.mean(delta, axis=1),
                np.mean(chroma, axis=1),
                np.mean(spectral_contrast, axis=1),
            ]
        )
        return feature_vector
    except Exception as exc:
        print(f"Skipping {file_path}: {exc}")
        return None


def load_and_merge(csv_paths):
    frames = []
    for csv_path in csv_paths:
        if not os.path.exists(csv_path):
            print(f"Warning: CSV not found, skipping -> {csv_path}")
            continue
        frame = pd.read_csv(csv_path)
        frame["source_csv"] = csv_path
        frames.append(frame)

    if not frames:
        raise FileNotFoundError("No valid CSV files were found.")

    combined = pd.concat(frames, ignore_index=True)
    required = ["filepath", "gender", "sentiment"]
    missing = [col for col in required if col not in combined.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    combined = combined.dropna(subset=["filepath", "gender", "sentiment"]).copy()
    combined["gender"] = combined["gender"].apply(normalize_gender)
    combined["sentiment"] = combined["sentiment"].apply(normalize_sentiment)
    return combined


def build_training_matrix(df):
    features = []
    kept_indices = []
    for idx, row in df.iterrows():
        if idx % 100 == 0:
            print(f"Feature extraction progress: {idx}/{len(df)}")
        vec = extract_features(row["filepath"])
        if vec is not None:
            features.append(vec)
            kept_indices.append(idx)
    filtered = df.iloc[kept_indices].reset_index(drop=True)
    return np.array(features), filtered


def split_with_weights(X, y, weights, test_size):
    stratify_target = y if len(set(y)) > 1 else None
    return train_test_split(
        X,
        y,
        weights,
        test_size=test_size,
        random_state=RANDOM_STATE,
        stratify=stratify_target,
    )


def train_classifier(task_name, model, X, y, weights, test_size):
    X_train, X_test, y_train, y_test, w_train, _ = split_with_weights(
        X, y, weights, test_size
    )
    model.fit(X_train, y_train, sample_weight=w_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1_w = f1_score(y_test, pred, average="weighted", zero_division=0)
    print(f"\n[{task_name}] Accuracy: {acc:.4f}")
    print(f"[{task_name}] Weighted F1: {f1_w:.4f}")
    print(classification_report(y_test, pred, zero_division=0))
    return model, {"accuracy": float(acc), "f1_weighted": float(f1_w)}


def train_sentiment_with_tuning(X, y, weights, test_size, tune_iterations):
    X_train, X_test, y_train, y_test, w_train, _ = split_with_weights(
        X, y, weights, test_size
    )

    base = RandomForestClassifier(
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    param_distributions = {
        "n_estimators": [300, 450, 600, 800],
        "max_depth": [None, 20, 30, 40],
        "min_samples_leaf": [1, 2, 3, 4],
        "max_features": ["sqrt", 0.6, 0.8],
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=base,
        param_distributions=param_distributions,
        n_iter=tune_iterations,
        scoring="f1_weighted",
        n_jobs=-1,
        cv=cv,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    search.fit(X_train, y_train, sample_weight=w_train)
    model = search.best_estimator_

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    f1_w = f1_score(y_test, pred, average="weighted", zero_division=0)
    print(f"\n[Sentiment] Best Params: {search.best_params_}")
    print(f"[Sentiment] Best CV Weighted F1: {search.best_score_:.4f}")
    print(f"[Sentiment] Holdout Accuracy: {acc:.4f}")
    print(f"[Sentiment] Holdout Weighted F1: {f1_w:.4f}")
    print(classification_report(y_test, pred, zero_division=0))

    metrics = {
        "accuracy": float(acc),
        "f1_weighted": float(f1_w),
        "cv_f1_weighted": float(search.best_score_),
        "best_params": search.best_params_,
        "strategy": "tuned",
    }
    return model, metrics


def train_sentiment_baseline(X, y, weights, test_size):
    model = RandomForestClassifier(
        n_estimators=600,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    model, metrics = train_classifier("Sentiment", model, X, y, weights, test_size)
    metrics["strategy"] = "baseline"
    return model, metrics


def main():
    args = parse_args()
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("1) Loading and normalizing label CSV files...")
    df = load_and_merge(args.csvs)
    print(f"Rows before feature extraction: {len(df)}")
    print(f"Gender classes: {dict(Counter(df['gender']))}")
    print(f"Sentiment classes: {dict(Counter(df['sentiment']))}")

    print("\n2) Extracting audio features...")
    X, df = build_training_matrix(df)
    if len(X) == 0:
        raise RuntimeError("No valid audio samples found for training.")
    print(f"Usable rows after feature extraction: {len(df)}")

    weights = np.ones(len(df), dtype=np.float32)
    weights[df["source_csv"] == args.custom_csv] = args.custom_weight

    metrics = {}

    print("\n3) Training gender model...")
    gender_model = RandomForestClassifier(
        n_estimators=450,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    gender_model, metrics["gender"] = train_classifier(
        "Gender", gender_model, X, df["gender"].values, weights, args.test_size
    )
    joblib.dump(gender_model, os.path.join(MODEL_DIR, "adv_gender_model.joblib"))

    print("\n4) Training sentiment model...")
    if args.tune_sentiment:
        tuned_model, tuned_metrics = train_sentiment_with_tuning(
            X,
            df["sentiment"].values,
            weights,
            args.test_size,
            args.tune_iterations,
        )
        print("\n[Sentiment] Training baseline candidate for no-regression check...")
        baseline_model, baseline_metrics = train_sentiment_baseline(
            X, df["sentiment"].values, weights, args.test_size
        )

        if tuned_metrics["f1_weighted"] >= baseline_metrics["f1_weighted"]:
            sentiment_model = tuned_model
            metrics["sentiment"] = tuned_metrics
            print("[Sentiment] Selected tuned model.")
        else:
            sentiment_model = baseline_model
            metrics["sentiment"] = baseline_metrics
            metrics["sentiment"]["fallback_from_tuned"] = True
            metrics["sentiment"]["tuned_f1_weighted"] = tuned_metrics["f1_weighted"]
            print("[Sentiment] Selected baseline model (tuned model underperformed).")
    else:
        sentiment_model, metrics["sentiment"] = train_sentiment_baseline(
            X, df["sentiment"].values, weights, args.test_size
        )
    joblib.dump(sentiment_model, os.path.join(MODEL_DIR, "adv_sentiment_model.joblib"))

    age_model_path = os.path.join(MODEL_DIR, "adv_age_model.joblib")
    if os.path.exists(age_model_path):
        os.remove(age_model_path)

    metadata = {
        "csvs": args.csvs,
        "custom_csv": args.custom_csv,
        "custom_weight": args.custom_weight,
        "tune_sentiment": args.tune_sentiment,
        "tune_iterations": args.tune_iterations,
        "num_samples": int(len(df)),
        "features_shape": [int(X.shape[0]), int(X.shape[1])],
        "metrics": metrics,
    }
    with open(os.path.join(MODEL_DIR, "training_metadata.json"), "w", encoding="utf-8") as fp:
        json.dump(metadata, fp, indent=2)

    print("\nDone. Saved models in advanced_models/")


if __name__ == "__main__":
    main()