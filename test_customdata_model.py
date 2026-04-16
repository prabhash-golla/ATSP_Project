import torch
import torch.nn as nn
import soundfile as sf
import os
import argparse
import pandas as pd
import torchaudio
from tqdm import tqdm
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

# --- 1. SETTINGS ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ID = "facebook/wav2vec2-base"
SAMPLING_RATE = 16000
WEIGHTS_PATH = "svarah_model.pth"

# Based on your file tree, the labels are inside the custom_dataset folder
DATASET_DIR = "custom_voice_data"
LABELS_CSV = "dataset_labels.csv"

# Label Mappings
GENDER_MAP = {"male": 1, "m": 1, "female": 0, "f": 0}

def get_age_bucket(age):
    """Buckets raw age into the 4 training classes."""
    try:
        age = int(age)
        if 18 <= age <= 30: return 0
        if 30 < age <= 45: return 1
        if 45 < age <= 60: return 2
        if age > 60: return 3
    except:
        return None
    return None

# --- 2. MODEL DEFINITION ---
class MultiTaskWav2Vec2(nn.Module):
    def __init__(self, model_id, use_dropout_head=True):
        super().__init__()
        # apply_spec_augment=False is critical for inference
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
        # Mean pooling across the sequence dimension
        hidden_states = torch.mean(outputs.last_hidden_state, dim=1)
        return self.gender_head(hidden_states), self.age_head(hidden_states)

# --- 3. EVALUATION FUNCTION ---
def evaluate_custom(weights_path):
    print("🧠 Loading model and weights...")
    if not os.path.exists(weights_path):
        print(f"❌ Error: {weights_path} not found!")
        return

    state_dict = torch.load(weights_path, map_location=DEVICE)
    # Auto-detect original Svarah head style vs fine-tuned dropout-head style.
    has_dropout_head = any(k.startswith("gender_head.3.") for k in state_dict.keys())
    model = MultiTaskWav2Vec2(MODEL_ID, use_dropout_head=has_dropout_head).to(DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)

    if not os.path.exists(LABELS_CSV):
        print(f"❌ Error: CSV file not found at {LABELS_CSV}")
        return
    df = pd.read_csv(LABELS_CSV)

    dir_files = [f for f in os.listdir(DATASET_DIR) if f.endswith(".wav")]
    
    # Reverse maps for readable printing
    G_LABELS = {0: "Female", 1: "Male"}
    A_LABELS = {0: "18-30", 1: "30-45", 2: "45-60", 3: "60+"}

    correct_g, correct_a, total = 0, 0, 0

    print(f"\n{'FILENAME':<40} | {'TRUE G/A':<15} | {'PRED G/A':<15} | {'STATUS'}")
    print("-" * 85)

    for _, row in df.iterrows():
        csv_filename = row['filename']
        actual_filename = next((f for f in dir_files if csv_filename in f), None)
        
        if not actual_filename:
            continue

        file_path = os.path.join(DATASET_DIR, actual_filename)

        try:
            # Ground Truth
            true_g_idx = GENDER_MAP.get(str(row['gender']).lower())
            true_a_idx = get_age_bucket(row['age'])
            
            # Inference
            speech, sr = sf.read(file_path)
            if len(speech.shape) > 1: speech = speech.mean(axis=1)
            if sr != SAMPLING_RATE:
                waveform = torch.from_numpy(speech).float().unsqueeze(0)
                waveform = torchaudio.transforms.Resample(sr, SAMPLING_RATE)(waveform)
                speech = waveform.squeeze(0).numpy()

            inputs = feature_extractor(speech, sampling_rate=SAMPLING_RATE, return_tensors="pt")
            with torch.no_grad():
                g_logits, a_logits = model(inputs.input_values.to(DEVICE))
            
            pred_g_idx = torch.argmax(g_logits).item()
            pred_a_idx = torch.argmax(a_logits).item()

            # Scoring
            g_match = (pred_g_idx == true_g_idx)
            a_match = (pred_a_idx == true_a_idx)
            status = "✅" if (g_match and a_match) else "❌"

            # Print Details
            true_str = f"{G_LABELS[true_g_idx][0]}/{A_LABELS[true_a_idx]}"
            pred_str = f"{G_LABELS[pred_g_idx][0]}/{A_LABELS[pred_a_idx]}"
            print(f"{actual_filename[:38]:<40} | {true_str:<15} | {pred_str:<15} | {status}")

            if g_match: correct_g += 1
            if a_match: correct_a += 1
            total += 1

        except Exception as e:
            print(f"❌ Error on {actual_filename}: {e}")

    if total > 0:
        print("\n" + "="*40)
        print(f"Gender Accuracy: {(correct_g/total)*100:.2f}%")
        print(f"Age Accuracy:    {(correct_a/total)*100:.2f}%")
        print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Svarah model on custom CSV")
    parser.add_argument("--weights", default=WEIGHTS_PATH, help="Path to model checkpoint")
    args = parser.parse_args()
    evaluate_custom(args.weights)