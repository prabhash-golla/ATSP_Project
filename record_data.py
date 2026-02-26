import sounddevice as sd
from scipy.io.wavfile import write
import pandas as pd
import os
import uuid

# --- Configuration ---
DURATION = 5  # Length of recording in seconds
SAMPLE_RATE = 22050 # 22.05 kHz is a standard, efficient sample rate for voice
DATA_DIR = "custom_voice_data"
CSV_FILE = "dataset_labels.csv"

# Create the data directory if it doesn't exist
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

def record_and_label():
    print("\n" + "="*20)
    print("NEW AUDIO SAMPLE")
    print("="*20)
    
    # 1. Collect Labels First
    age = input("Enter speaker Age (e.g., 25): ")
    gender = input("Enter speaker Gender (e.g., Male/Female/Other): ")
    sentiment = input("Enter speaker Sentiment (e.g., Happy, Sad, Neutral, Angry): ")
    
    # Generate a unique filename using a random UUID
    filename = f"sample_{uuid.uuid4().hex[:8]}.wav"
    filepath = os.path.join(DATA_DIR, filename)

    # 2. Record Audio
    input(f"\nPress ENTER to start recording for {DURATION} seconds...")
    print("🔴 Recording... Speak now!")
    
    # Record mono audio (channels=1)
    audio_data = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
    sd.wait()  # Wait until the recording is finished
    print("🟢 Recording complete.")

    # 3. Save the Audio File
    write(filepath, SAMPLE_RATE, audio_data)
    
    # 4. Save Labels to our CSV manifest
    new_data = {
        "filename": filename,
        "filepath": filepath,
        "age": age,
        "gender": gender,
        "sentiment": sentiment
    }
    
    # Append to CSV (create it if it doesn't exist)
    if os.path.isfile(CSV_FILE):
        df = pd.read_csv(CSV_FILE)
        # Using concat as append is deprecated in newer pandas versions
        df = pd.concat([df, pd.DataFrame([new_data])], ignore_index=True)
    else:
        df = pd.DataFrame([new_data])
        
    df.to_csv(CSV_FILE, index=False)
    print(f"\n✅ Success! Saved {filename} and updated {CSV_FILE}.")

if __name__ == "__main__":
    while True:
        record_and_label()
        cont = input("\nWould you like to record another sample? (y/n): ")
        if cont.lower() != 'y':
            print("Dataset collection stopped. Happy training!")
            break