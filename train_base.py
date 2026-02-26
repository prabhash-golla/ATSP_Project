import pandas as pd
import numpy as np
import librosa
import os
import joblib
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

BASE_CSV = "ravdess_labels.csv"
MODEL_DIR = "base_models"

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast') 
        mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
        return np.mean(mfccs.T, axis=0)
    except Exception as e:
        print(f"❌ Error loading {file_path}: {e}")
        return None

print("Loading RAVDESS dataset and extracting features (This will take a few minutes!)...")
df = pd.read_csv(BASE_CSV)

features, valid_indices = [], []
for index, row in df.iterrows():
    data = extract_features(row['filepath'])
    if data is not None:
        features.append(data)
        valid_indices.append(index)

df = df.iloc[valid_indices]
X = np.array(features)

print("Training BASE Models...")
# Age 
age_model = RandomForestRegressor(n_estimators=100, random_state=42)
age_model.fit(X, df['age'].values)

# Gender
gender_model = RandomForestClassifier(n_estimators=100, random_state=42)
gender_model.fit(X, df['gender'].values)

# Sentiment
sentiment_model = RandomForestClassifier(n_estimators=100, random_state=42)
sentiment_model.fit(X, df['sentiment'].values)

joblib.dump(age_model, os.path.join(MODEL_DIR, 'base_age_model.joblib'))
joblib.dump(gender_model, os.path.join(MODEL_DIR, 'base_gender_model.joblib'))
joblib.dump(sentiment_model, os.path.join(MODEL_DIR, 'base_sentiment_model.joblib'))
print("🎉 Base models trained and saved to /base_models!")