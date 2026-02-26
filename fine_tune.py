import pandas as pd
import numpy as np
import librosa
import os
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

BASE_CSV = "ravdess_labels.csv"
CUSTOM_CSV = "dataset_labels.csv"
MODEL_DIR = "finetuned_models"

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast') 
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        return np.mean(mfccs.T, axis=0)
    except:
        return None

print("1. Merging datasets...")
try:
    df_base = pd.read_csv(BASE_CSV)
    df_custom = pd.read_csv(CUSTOM_CSV)
    # Combine them. You can duplicate your custom data here if you want to give it more weight!
    df_combined = pd.concat([df_base, df_custom], ignore_index=True)
except FileNotFoundError:
    print("Error: Make sure both ravdess_labels.csv and dataset_labels.csv exist!")
    exit()

print("2. Extracting features from COMBINED dataset...")
features, valid_indices = [], []
for index, row in df_combined.iterrows():
    data = extract_features(row['filepath'])
    if data is not None:
        features.append(data)
        valid_indices.append(index)

df_combined = df_combined.iloc[valid_indices]
X = np.array(features)

print("3. Training FINE-TUNED Models...")
age_model = RandomForestRegressor(n_estimators=150, random_state=42)
age_model.fit(X, df_combined['age'].values)

gender_model = RandomForestClassifier(n_estimators=150, random_state=42)
gender_model.fit(X, df_combined['gender'].values)

sentiment_model = RandomForestClassifier(n_estimators=150, random_state=42)
sentiment_model.fit(X, df_combined['sentiment'].values)

joblib.dump(age_model, os.path.join(MODEL_DIR, 'finetuned_age_model.joblib'))
joblib.dump(gender_model, os.path.join(MODEL_DIR, 'finetuned_gender_model.joblib'))
joblib.dump(sentiment_model, os.path.join(MODEL_DIR, 'finetuned_sentiment_model.joblib'))
print("🎉 Master 'Fine-Tuned' models trained and saved to /finetuned_models!")