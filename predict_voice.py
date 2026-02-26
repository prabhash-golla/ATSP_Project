import sounddevice as sd
from scipy.io.wavfile import write
import librosa
import numpy as np
import joblib
import os
import warnings

# Suppress some of the messy librosa/resampy warnings for a cleaner terminal
warnings.filterwarnings("ignore")

# --- Configuration ---
DURATION = 5  # Length of your recording
SAMPLE_RATE = 22050
MODEL_DIR = "finetuned_models" # Pointing directly to your custom models
TEMP_WAV = "temp_prediction.wav"

def extract_features(file_path):
    """Extracts MFCC features to match how the models were trained."""
    try:
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast') 
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        return mfccs_scaled
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

# 1. Load the Fine-Tuned Models
print(f"Loading models from '{MODEL_DIR}'...")
try:
    age_model = joblib.load(os.path.join(MODEL_DIR, 'finetuned_age_model.joblib'))
    gender_model = joblib.load(os.path.join(MODEL_DIR, 'finetuned_gender_model.joblib'))
    sentiment_model = joblib.load(os.path.join(MODEL_DIR, 'finetuned_sentiment_model.joblib'))
    print("✅ Models loaded successfully!\n")
except FileNotFoundError:
    print(f"❌ Error: Models not found in the '{MODEL_DIR}' directory.")
    print("Please make sure you have successfully run the finetune_models.py script first!")
    exit()

# 2. Record the User's Voice
print("="*40)
input("Press ENTER to start recording for 5 seconds...")
print("🔴 Recording... Speak clearly!")

audio_data = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
sd.wait()
print("🟢 Recording complete. Analyzing your voice...")

# Save temporarily so librosa can extract features
write(TEMP_WAV, SAMPLE_RATE, audio_data)

# 3. Extract Features and Predict
features = extract_features(TEMP_WAV)

if features is not None:
    # Reshape the 1D array into a 2D array because scikit-learn expects it
    features_reshaped = features.reshape(1, -1)

    # Make Predictions!
    predicted_age = age_model.predict(features_reshaped)[0]
    predicted_gender = gender_model.predict(features_reshaped)[0]
    predicted_sentiment = sentiment_model.predict(features_reshaped)[0]

    # 4. Display Results
    print("\n" + "="*40)
    print("🎙️  VOICE ANALYSIS RESULTS  🎙️")
    print("="*40)
    print(f" Predicted Age       : {int(predicted_age)} years old")
    print(f" Predicted Gender    : {predicted_gender}")
    print(f" Predicted Sentiment : {predicted_sentiment}")
    print("="*40)
else:
    print("Failed to extract features from the recording.")

# 5. Clean up the temporary audio file
if os.path.exists(TEMP_WAV):
    os.remove(TEMP_WAV)