import argparse
import json
import os
from typing import Dict, List, Tuple

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained voice models on labeled CSV datasets."
    )
    parser.add_argument(
        "--model-dir",
        default="finetuned_models",
        help="Directory containing model artifacts.",
    )
    parser.add_argument(
        "--gender-model",
        default="finetuned_gender_model.joblib",
        help="Gender model filename inside model-dir.",
    )
    parser.add_argument(
        "--sentiment-model",
        default="finetuned_sentiment_model.joblib",
        help="Sentiment model filename inside model-dir.",
    )
    parser.add_argument(
        "--csvs",
        nargs="+",
        default=["dataset_labels.csv", "ravdess_labels.csv"],
        help="Label CSV files to evaluate.",
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation_reports",
        help="Directory where reports are saved.",
    )
    return parser.parse_args()


def normalize_gender(value: str) -> str:
    text = str(value).strip().lower()
    if text in {"m", "male", "man", "boy"}:
        return "Male"
    if text in {"f", "female", "woman", "girl"}:
        return "Female"
    return str(value).strip().title()


def normalize_sentiment(value: str) -> str:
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


def extract_features(file_path: str):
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
    except Exception:
        return None


def load_frames(csv_paths: List[str]) -> pd.DataFrame:
    frames = []
    for csv_path in csv_paths:
        if not os.path.exists(csv_path):
            print(f"Warning: missing CSV -> {csv_path}")
            continue
        frame = pd.read_csv(csv_path)
        frame["source_csv"] = csv_path
        frames.append(frame)

    if not frames:
        raise FileNotFoundError("No valid CSV files were found to evaluate.")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.dropna(subset=["filepath", "gender", "sentiment"]).copy()
    combined["gender"] = combined["gender"].apply(normalize_gender)
    combined["sentiment"] = combined["sentiment"].apply(normalize_sentiment)
    return combined


def build_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    features = []
    rows = []
    for idx, row in df.iterrows():
        if idx % 200 == 0:
            print(f"Feature extraction: {idx}/{len(df)}")
        vec = extract_features(row["filepath"])
        if vec is not None:
            features.append(vec)
            rows.append(row)
    if not features:
        raise RuntimeError("No valid audio features extracted from evaluation data.")
    filtered = pd.DataFrame(rows).reset_index(drop=True)
    return np.array(features), filtered


def evaluate_task(y_true, y_pred) -> Dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
    }


def save_confusion_csv(y_true, y_pred, out_path: str):
    labels = sorted(set(list(y_true) + list(y_pred)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    cm_df.index.name = "true"
    cm_df.to_csv(out_path)


def evaluate_subset(
    name: str,
    df: pd.DataFrame,
    X: np.ndarray,
    gender_model,
    sentiment_model,
    output_dir: str,
) -> Dict:
    y_gender = df["gender"].values
    y_sentiment = df["sentiment"].values

    pred_gender = gender_model.predict(X)
    pred_sentiment = sentiment_model.predict(X)

    metrics = {
        "name": name,
        "num_samples": int(len(df)),
        "gender": evaluate_task(y_gender, pred_gender),
        "sentiment": evaluate_task(y_sentiment, pred_sentiment),
    }

    save_confusion_csv(
        y_gender,
        pred_gender,
        os.path.join(output_dir, f"{name}_gender_confusion.csv"),
    )
    save_confusion_csv(
        y_sentiment,
        pred_sentiment,
        os.path.join(output_dir, f"{name}_sentiment_confusion.csv"),
    )
    return metrics


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    gender_model_path = os.path.join(args.model_dir, args.gender_model)
    sentiment_model_path = os.path.join(args.model_dir, args.sentiment_model)

    if not os.path.exists(gender_model_path):
        raise FileNotFoundError(f"Gender model missing: {gender_model_path}")
    if not os.path.exists(sentiment_model_path):
        raise FileNotFoundError(f"Sentiment model missing: {sentiment_model_path}")

    print("Loading models...")
    gender_model = joblib.load(gender_model_path)
    sentiment_model = joblib.load(sentiment_model_path)

    print("Loading evaluation data...")
    df_all = load_frames(args.csvs)

    print("Building feature matrix for full evaluation set...")
    X_all, df_all = build_matrix(df_all)

    report = {
        "model_dir": args.model_dir,
        "csvs": args.csvs,
        "overall": evaluate_subset("overall", df_all, X_all, gender_model, sentiment_model, args.output_dir),
        "per_csv": {},
    }

    for csv_name in sorted(df_all["source_csv"].unique()):
        subset = df_all[df_all["source_csv"] == csv_name].reset_index(drop=True)
        if len(subset) == 0:
            continue
        print(f"Evaluating subset: {csv_name} ({len(subset)} samples)")
        X_subset, subset_filtered = build_matrix(subset)
        key = os.path.splitext(os.path.basename(csv_name))[0]
        report["per_csv"][csv_name] = evaluate_subset(
            key,
            subset_filtered,
            X_subset,
            gender_model,
            sentiment_model,
            args.output_dir,
        )

    report_path = os.path.join(args.output_dir, "evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)

    print("\nEvaluation complete")
    print(f"Report JSON: {report_path}")
    print(
        f"Overall gender accuracy: {report['overall']['gender']['accuracy']:.4f} | "
        f"Overall sentiment accuracy: {report['overall']['sentiment']['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
