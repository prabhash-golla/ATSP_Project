import os
import warnings

import joblib
import librosa
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write

warnings.filterwarnings("ignore")

# --- Configuration ---
DURATION = 5
SAMPLE_RATE = 16000
MODEL_DIR_CANDIDATES = ["finetuned_models", "advanced_models"]
TEMP_WAV = "temp_prediction.wav"

gender_model = None
sentiment_model = None

for model_dir in MODEL_DIR_CANDIDATES:
    gender_candidates = [
        os.path.join(model_dir, "finetuned_gender_model.joblib"),
        os.path.join(model_dir, "adv_gender_model.joblib"),
    ]
    sentiment_candidates = [
        os.path.join(model_dir, "finetuned_sentiment_model.joblib"),
        os.path.join(model_dir, "adv_sentiment_model.joblib"),
    ]
    gender_path = next((p for p in gender_candidates if os.path.exists(p)), None)
    sentiment_path = next((p for p in sentiment_candidates if os.path.exists(p)), None)

    if gender_path and sentiment_path:
        print(f"Loading models from '{model_dir}'...")
        gender_model = joblib.load(gender_path)
        sentiment_model = joblib.load(sentiment_path)
        print("✅ System Ready!\n")
        break

if gender_model is None or sentiment_model is None:
    print("❌ Error: No trained model files found. Run fine_tune.py first!")
    exit()

def extract_features(file_path):
    """Feature extraction must match the training pipeline exactly."""
    audio, sr = librosa.load(file_path, sr=16000)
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

# Record
print("="*40)
input("Press ENTER to start recording for 5 seconds...")
print("🔴 Recording... Speak clearly!")

audio_data = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
sd.wait()
print("🟢 Recording complete. Extracting audio features...")

write(TEMP_WAV, SAMPLE_RATE, audio_data)

# Predict
features = extract_features(TEMP_WAV)

predicted_gender = gender_model.predict(features)[0]
predicted_sentiment = sentiment_model.predict(features)[0]

print("\n" + "="*40)
print("🎙️  ADVANCED VOICE ANALYSIS  🎙️")
print("="*40)
print(f" Predicted Gender    : {predicted_gender}")
print(f" Predicted Sentiment : {predicted_sentiment}")
print("="*40)

if os.path.exists(TEMP_WAV):
    os.remove(TEMP_WAV)