import argparse
import os
import warnings

import joblib
import librosa
import numpy as np
import sounddevice as sd
import torch
import torch.nn as nn
from scipy.io.wavfile import write
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

warnings.filterwarnings("ignore")

SAMPLING_RATE = 16000
MODEL_ID = "facebook/wav2vec2-base"
TEMP_WAV = "temp_all3_prediction.wav"

GENDER_LABELS = {0: "Female", 1: "Male"}
AGE_LABELS = {0: "18-30", 1: "30-45", 2: "45-60", 3: "60+"}


class MultiTaskWav2Vec2(nn.Module):
    def __init__(self, model_id, use_dropout_head=True):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_id, apply_spec_augment=False)
        if use_dropout_head:
            self.gender_head = nn.Sequential(
                nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 2)
            )
            self.age_head = nn.Sequential(
                nn.Linear(768, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 4)
            )
        else:
            self.gender_head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 2))
            self.age_head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 4))

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        pooled = torch.mean(outputs.last_hidden_state, dim=1)
        return self.gender_head(pooled), self.age_head(pooled)


def load_svarah_model(weights_path, device):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Missing Svarah checkpoint: {weights_path}")
    state = torch.load(weights_path, map_location=device)
    has_dropout_head = any(k.startswith("gender_head.3.") for k in state.keys())
    model = MultiTaskWav2Vec2(MODEL_ID, use_dropout_head=has_dropout_head).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_sentiment_model():
    candidates = [
        "finetuned_models/finetuned_sentiment_model.joblib",
        "advanced_models/adv_sentiment_model.joblib",
    ]
    model_path = next((p for p in candidates if os.path.exists(p)), None)
    if model_path is None:
        raise FileNotFoundError("No sentiment model found in finetuned_models or advanced_models")
    print(f"Loaded sentiment model: {model_path}")
    return joblib.load(model_path)


def load_custom_age_regressor():
    path = "custom_models/custom_age_model.joblib"
    if os.path.exists(path):
        print(f"Loaded age regressor: {path}")
        return joblib.load(path)
    print("Age regressor not found, falling back to Svarah age-group head")
    return None


def record_audio(duration):
    input(f"Press ENTER to start recording for {duration} seconds...")
    print(f"Recording {duration} seconds... Speak now.")
    audio = sd.rec(
        int(duration * SAMPLING_RATE),
        samplerate=SAMPLING_RATE,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    write(TEMP_WAV, SAMPLING_RATE, audio)
    return TEMP_WAV


def extract_sentiment_features(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLING_RATE)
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
    return feature_vector.reshape(1, -1)


def extract_age_features(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLING_RATE)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0).reshape(1, -1)


def age_to_bucket_label(age_years):
    age = float(age_years)
    if 18 <= age <= 30:
        return "18-30"
    if 30 < age <= 45:
        return "30-45"
    if 45 < age <= 60:
        return "45-60"
    if age > 60:
        return "60+"
    return "Unknown"


def predict_gender_age(audio_path, svarah_model, feature_extractor, device):
    audio, _ = librosa.load(audio_path, sr=SAMPLING_RATE)
    inputs = feature_extractor(audio, sampling_rate=SAMPLING_RATE, return_tensors="pt")
    with torch.no_grad():
        g_logits, a_logits = svarah_model(inputs.input_values.to(device))
    g_idx = int(torch.argmax(g_logits, dim=1).item())
    a_idx = int(torch.argmax(a_logits, dim=1).item())
    g_conf = float(torch.softmax(g_logits, dim=1).max().item())
    a_conf = float(torch.softmax(a_logits, dim=1).max().item())
    return GENDER_LABELS.get(g_idx, str(g_idx)), AGE_LABELS.get(a_idx, str(a_idx)), g_conf, a_conf


def main():
    parser = argparse.ArgumentParser(
        description="Interactive multi-voice test: predicts Gender + AgeGroup + Sentiment in one go"
    )
    parser.add_argument("--weights", default="svarah_model_finetuned_custom.pth", help="Svarah checkpoint")
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds")
    parser.add_argument(
        "--audio-file",
        default=None,
        help="Optional single audio file input for one-shot prediction",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Loading models once...")

    svarah_model = load_svarah_model(args.weights, device)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
    sentiment_model = load_sentiment_model()
    age_regressor = load_custom_age_regressor()

    if args.audio_file:
        if not os.path.exists(args.audio_file):
            raise FileNotFoundError(f"Audio file not found: {args.audio_file}")
        gender, age_group, g_conf, a_conf = predict_gender_age(
            args.audio_file, svarah_model, feature_extractor, device
        )
        sentiment = sentiment_model.predict(extract_sentiment_features(args.audio_file))[0]
        age_years = None
        if age_regressor is not None:
            age_years = float(age_regressor.predict(extract_age_features(args.audio_file))[0])
            age_group = age_to_bucket_label(age_years)
        print("\n" + "=" * 52)
        print("ALL-3 PREDICTION RESULT")
        print("=" * 52)
        print(f"Input file         : {args.audio_file}")
        print(f"Predicted Gender   : {gender} ({g_conf*100:.1f}%)")
        if age_years is not None:
            print(f"Predicted Age      : {age_years:.1f} years")
            print(f"Predicted AgeGroup : {age_group}")
        else:
            print(f"Predicted AgeGroup : {age_group} ({a_conf*100:.1f}%)")
        print(f"Predicted Sentiment: {sentiment}")
        print("=" * 52)
        return

    while True:
        try:
            wav_path = record_audio(args.duration)

            gender, age_group, g_conf, a_conf = predict_gender_age(
                wav_path, svarah_model, feature_extractor, device
            )
            sentiment = sentiment_model.predict(extract_sentiment_features(wav_path))[0]
            age_years = None
            if age_regressor is not None:
                age_years = float(age_regressor.predict(extract_age_features(wav_path))[0])
                age_group = age_to_bucket_label(age_years)

            print("\n" + "=" * 52)
            print("ALL-3 VOICE ANALYSIS")
            print("=" * 52)
            print(f"Predicted Gender   : {gender} ({g_conf*100:.1f}%)")
            if age_years is not None:
                print(f"Predicted Age      : {age_years:.1f} years")
                print(f"Predicted AgeGroup : {age_group}")
            else:
                print(f"Predicted AgeGroup : {age_group} ({a_conf*100:.1f}%)")
            print(f"Predicted Sentiment: {sentiment}")
            print("=" * 52)

            more = input("Do you want to give one more voice sample? (y/n): ").strip().lower()
            if more not in {"y", "yes"}:
                print("Exiting multi-voice test.")
                break
        finally:
            if os.path.exists(TEMP_WAV):
                os.remove(TEMP_WAV)


if __name__ == "__main__":
    main()
