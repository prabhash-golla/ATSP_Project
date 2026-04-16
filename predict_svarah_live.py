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

MODEL_ID = "facebook/wav2vec2-base"
SAMPLING_RATE = 16000
TEMP_WAV = "temp_svarah_prediction.wav"

GENDER_LABELS = {0: "Female", 1: "Male"}
AGE_LABELS = {0: "18-30", 1: "30-45", 2: "45-60", 3: "60+"}


class MultiTaskWav2Vec2(nn.Module):
    def __init__(self, model_id, use_dropout_head=True):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_id, apply_spec_augment=False)
        if use_dropout_head:
            self.gender_head = nn.Sequential(
                nn.Linear(768, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 2),
            )
            self.age_head = nn.Sequential(
                nn.Linear(768, 256),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(256, 4),
            )
        else:
            self.gender_head = nn.Sequential(
                nn.Linear(768, 256),
                nn.ReLU(),
                nn.Linear(256, 2),
            )
            self.age_head = nn.Sequential(
                nn.Linear(768, 256),
                nn.ReLU(),
                nn.Linear(256, 4),
            )

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        pooled = torch.mean(outputs.last_hidden_state, dim=1)
        return self.gender_head(pooled), self.age_head(pooled)


def load_model(weights_path, device):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    state = torch.load(weights_path, map_location=device)
    has_dropout_head = any(k.startswith("gender_head.3.") for k in state.keys())
    model = MultiTaskWav2Vec2(MODEL_ID, use_dropout_head=has_dropout_head).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def load_audio(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLING_RATE)
    return audio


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


def extract_mfcc_features(file_path):
    audio, sr = librosa.load(file_path, sr=SAMPLING_RATE)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0).reshape(1, -1)


def load_custom_age_regressor():
    path = "custom_models/custom_age_model.joblib"
    if os.path.exists(path):
        return joblib.load(path), path
    return None, None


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


def predict(model, feature_extractor, audio, device):
    inputs = feature_extractor(audio, sampling_rate=SAMPLING_RATE, return_tensors="pt")
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        gender_logits, age_logits = model(input_values)

    gender_idx = int(torch.argmax(gender_logits, dim=1).item())
    age_idx = int(torch.argmax(age_logits, dim=1).item())

    gender_probs = torch.softmax(gender_logits, dim=1).squeeze(0).cpu().numpy()
    age_probs = torch.softmax(age_logits, dim=1).squeeze(0).cpu().numpy()

    return {
        "gender": GENDER_LABELS.get(gender_idx, str(gender_idx)),
        "age_group": AGE_LABELS.get(age_idx, str(age_idx)),
        "gender_confidence": float(np.max(gender_probs)),
        "age_confidence": float(np.max(age_probs)),
    }


def main():
    parser = argparse.ArgumentParser(description="Live/file inference for fine-tuned Svarah model")
    parser.add_argument(
        "--weights",
        default="svarah_model_finetuned_custom.pth",
        help="Path to fine-tuned Svarah checkpoint",
    )
    parser.add_argument(
        "--audio-file",
        default=None,
        help="Optional audio file path for prediction (if omitted, microphone recording is used)",
    )
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = load_model(args.weights, device)
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
    age_regressor, age_regressor_path = load_custom_age_regressor()

    temp_created = False
    audio_path = args.audio_file

    if audio_path is None:
        audio_path = record_audio(args.duration)
        temp_created = True

    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    audio = load_audio(audio_path)
    result = predict(model, feature_extractor, audio, device)

    age_years = None
    age_bucket = result["age_group"]
    age_source = "svarah_age_head"
    if age_regressor is not None:
        age_years = float(age_regressor.predict(extract_mfcc_features(audio_path))[0])
        age_bucket = age_to_bucket_label(age_years)
        age_source = f"custom_age_regressor ({age_regressor_path})"

    print("\n" + "=" * 46)
    print("SVARAH FINE-TUNED PREDICTION")
    print("=" * 46)
    print(f"Input file         : {audio_path}")
    print(f"Predicted Gender   : {result['gender']} ({result['gender_confidence']*100:.1f}%)")
    if age_years is not None:
        print(f"Predicted Age      : {age_years:.1f} years")
        print(f"Predicted AgeGroup : {age_bucket}")
        print(f"Age source         : {age_source}")
    else:
        print(f"Predicted AgeGroup : {result['age_group']} ({result['age_confidence']*100:.1f}%)")
    print("=" * 46)

    if temp_created and os.path.exists(TEMP_WAV):
        os.remove(TEMP_WAV)


if __name__ == "__main__":
    main()
