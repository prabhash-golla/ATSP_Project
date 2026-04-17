import sounddevice as sd
from scipy.io.wavfile import write
import pandas as pd
import os
import uuid


DURATION = 5  
SAMPLE_RATE = 22050 
DATA_DIR = "custom_voice_data"
CSV_FILE = "dataset_labels.csv"


if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

def record_and_label():
    print("\n" + "="*20)
    print("NEW AUDIO SAMPLE")
    print("="*20)
    
    
    age = input("Enter speaker Age (e.g., 25): ")
    gender = input("Enter speaker Gender (e.g., Male/Female/Other): ")
    sentiment = input("Enter speaker Sentiment (e.g., Happy, Sad, Neutral, Angry): ")
    
    
    filename = f"sample_{uuid.uuid4().hex[:8]}.wav"
    filepath = os.path.join(DATA_DIR, filename)

    
    input(f"\nPress ENTER to start recording for {DURATION} seconds...")
    print("Recording... Speak now!")
    
    
    audio_data = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
    sd.wait()  
    print("Recording complete.")

    
    write(filepath, SAMPLE_RATE, audio_data)
    
    
    new_data = {
        "filename": filename,
        "filepath": filepath,
        "age": age,
        "gender": gender,
        "sentiment": sentiment
    }
    
    
    if os.path.isfile(CSV_FILE):
        df = pd.read_csv(CSV_FILE)  
        df = pd.concat([df, pd.DataFrame([new_data])], ignore_index=True)
    else:
        df = pd.DataFrame([new_data])
        
    df.to_csv(CSV_FILE, index=False)
    print(f"\nSuccess! Saved {filename} and updated {CSV_FILE}.")

if __name__ == "__main__":
    while True:
        record_and_label()
        cont = input("\nWould you like to record another sample? (y/n): ")
        if cont.lower() != 'y':
            print("Dataset collection stopped. Happy training!")
            break