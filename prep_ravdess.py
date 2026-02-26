import os
import pandas as pd

RAVDESS_DIR = "ravdess_data"
OUTPUT_CSV = "ravdess_labels.csv"

# RAVDESS Emotion mapping
emotion_map = {
    '01': 'Neutral', '02': 'Calm', '03': 'Happy', 
    '04': 'Sad', '05': 'Angry', '06': 'Fearful', 
    '07': 'Disgust', '08': 'Surprised'
}

data = []

print("Scanning RAVDESS audio files...")
# Walk through all Actor folders
for root, dirs, files in os.walk(RAVDESS_DIR):
    for file in files:
        if file.endswith(".wav"):
            # RAVDESS filenames look like: 03-01-03-01-02-01-01.wav
            parts = file.split('.')[0].split('-')
            
            if len(parts) == 7:
                emotion_code = parts[2]
                actor_id = int(parts[6])
                
                # Odd actor IDs are Male, Even are Female
                gender = "Male" if actor_id % 2 != 0 else "Female"
                sentiment = emotion_map.get(emotion_code, "Unknown")
                
                # RAVDESS doesn't have age, assigning a default proxy
                age = 25 
                
                data.append({
                    "filename": file,
                    "filepath": os.path.join(root, file),
                    "age": age,
                    "gender": gender,
                    "sentiment": sentiment
                })

df = pd.DataFrame(data)
df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Created {OUTPUT_CSV} with {len(df)} labeled audio files!")