import argparse
import os
from contextlib import nullcontext

import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from sklearn.model_selection import train_test_split
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model


MODEL_ID = "facebook/wav2vec2-base"
SAMPLING_RATE = 16000

GENDER_MAP = {
    "female": 0,
    "f": 0,
    "male": 1,
    "m": 1,
}
AGE_BUCKET_LABELS = {0: "18-30", 1: "30-45", 2: "45-60", 3: "60+"}


def age_to_bucket(age_value):
    try:
        age = int(float(age_value))
    except Exception:
        return None

    if 18 <= age <= 30:
        return 0
    if 30 < age <= 45:
        return 1
    if 45 < age <= 60:
        return 2
    if age > 60:
        return 3
    return None


class CustomVoiceDataset(Dataset):
    def __init__(self, dataframe, feature_extractor, max_duration=5.0):
        self.df = dataframe.reset_index(drop=True)
        self.feature_extractor = feature_extractor
        self.max_samples = int(max_duration * SAMPLING_RATE)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_path = row["filepath"]

        if not os.path.exists(file_path):
            return None

        try:
            audio, sr = sf.read(file_path)
            waveform = torch.tensor(audio, dtype=torch.float32)

            if waveform.ndim > 1:
                waveform = waveform.mean(dim=1)

            waveform = waveform.unsqueeze(0)
            if sr != SAMPLING_RATE:
                waveform = torchaudio.transforms.Resample(sr, SAMPLING_RATE)(waveform)
            waveform = waveform.squeeze(0)

            if waveform.numel() > self.max_samples:
                waveform = waveform[: self.max_samples]

            inputs = self.feature_extractor(
                waveform,
                sampling_rate=SAMPLING_RATE,
                return_tensors="pt",
            )

            return {
                "input_values": inputs.input_values.squeeze(0),
                "gender": torch.tensor(int(row["gender_idx"]), dtype=torch.long),
                "age": torch.tensor(int(row["age_idx"]), dtype=torch.long),
            }
        except Exception:
            return None


def collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None

    padded_input = pad_sequence(
        [item["input_values"] for item in batch],
        batch_first=True,
    )

    return {
        "input_values": padded_input,
        "gender": torch.stack([item["gender"] for item in batch]),
        "age": torch.stack([item["age"] for item in batch]),
    }


class MultiTaskWav2Vec2(nn.Module):
    def __init__(self, model_id):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_id, apply_spec_augment=False)
        self.wav2vec2.feature_extractor._freeze_parameters()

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

    def forward(self, input_values):
        outputs = self.wav2vec2(input_values)
        pooled = torch.mean(outputs.last_hidden_state, dim=1)
        return self.gender_head(pooled), self.age_head(pooled)


def prepare_dataframe(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Missing CSV: {csv_path}")

    df = pd.read_csv(csv_path)
    required = ["filepath", "gender", "age"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")

    df["gender_norm"] = df["gender"].astype(str).str.strip().str.lower()
    df["gender_idx"] = df["gender_norm"].map(GENDER_MAP)
    df["age_idx"] = df["age"].apply(age_to_bucket)

    df = df.dropna(subset=["gender_idx", "age_idx", "filepath"]).copy()
    df["gender_idx"] = df["gender_idx"].astype(int)
    df["age_idx"] = df["age_idx"].astype(int)

    if len(df) < 4:
        raise ValueError(
            "Not enough valid labeled samples for fine-tuning. Need at least 4 rows with valid age/gender/filepath."
        )

    return df


def load_weights(model, weights_path, device):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Pretrained weights not found: {weights_path}")

    checkpoint = torch.load(weights_path, map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded weights from {weights_path}")
    if missing:
        print(f"Missing keys while loading: {len(missing)}")
    if unexpected:
        print(f"Unexpected keys while loading: {len(unexpected)}")


def run_epoch(model, loader, optimizer, criterion, device, scaler, train_mode):
    if train_mode:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    correct_g = 0
    correct_a = 0
    total = 0

    pbar = tqdm(loader, leave=False)
    for batch in pbar:
        if batch is None:
            continue

        input_values = batch["input_values"].to(device)
        g_targets = batch["gender"].to(device)
        a_targets = batch["age"].to(device)

        if train_mode:
            optimizer.zero_grad(set_to_none=True)

        autocast_ctx = torch.amp.autocast("cuda") if device.type == "cuda" else nullcontext()
        with autocast_ctx:
            g_logits, a_logits = model(input_values)
            loss = criterion(g_logits, g_targets) + criterion(a_logits, a_targets)

        if train_mode:
            if device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        correct_g += (torch.argmax(g_logits, dim=1) == g_targets).sum().item()
        correct_a += (torch.argmax(a_logits, dim=1) == a_targets).sum().item()
        total += g_targets.size(0)

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    if total == 0:
        return {"loss": 0.0, "gender_acc": 0.0, "age_acc": 0.0}

    return {
        "loss": total_loss / max(1, len(loader)),
        "gender_acc": correct_g / total,
        "age_acc": correct_a / total,
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune svarah_model.pth on custom_voice_data")
    parser.add_argument("--weights", default="svarah_model.pth", help="Path to pretrained svarah weights")
    parser.add_argument("--csv", default="dataset_labels.csv", help="CSV containing filepath, age, gender")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-duration", type=float, default=5.0)
    parser.add_argument("--output", default="svarah_model_finetuned_custom.pth")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.2)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = prepare_dataframe(args.csv)
    print(f"Valid training rows: {len(df)}")
    print("Age bucket distribution:")
    for bucket, count in df["age_idx"].value_counts().sort_index().items():
        print(f"  {AGE_BUCKET_LABELS.get(bucket, str(bucket))}: {count}")
    if df["age_idx"].nunique() < 2:
        only_bucket = int(df["age_idx"].iloc[0])
        print(
            "WARNING: Only one age bucket is present in dataset_labels.csv. "
            f"Model will learn mostly '{AGE_BUCKET_LABELS.get(only_bucket, only_bucket)}'. "
            "Collect ages from multiple ranges (30-45, 45-60, 60+) for meaningful age-group prediction."
        )

    stratify_col = None
    if df["gender_idx"].nunique() > 1 and len(df) >= 8:
        stratify_col = df["gender_idx"]

    train_df, val_df = train_test_split(
        df,
        test_size=args.val_size,
        random_state=args.seed,
        stratify=stratify_col,
    )

    extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
    train_ds = CustomVoiceDataset(train_df, extractor, max_duration=args.max_duration)
    val_ds = CustomVoiceDataset(val_df, extractor, max_duration=args.max_duration)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    model = MultiTaskWav2Vec2(MODEL_ID).to(device)
    load_weights(model, args.weights, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_state = None

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        train_metrics = run_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scaler,
            train_mode=True,
        )

        with torch.no_grad():
            val_metrics = run_epoch(
                model,
                val_loader,
                optimizer,
                criterion,
                device,
                scaler,
                train_mode=False,
            )

        score = val_metrics["gender_acc"] + val_metrics["age_acc"]
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        print(
            f"train loss={train_metrics['loss']:.4f}, "
            f"train gender={train_metrics['gender_acc']*100:.1f}%, "
            f"train age={train_metrics['age_acc']*100:.1f}%"
        )
        print(
            f"val   loss={val_metrics['loss']:.4f}, "
            f"val   gender={val_metrics['gender_acc']*100:.1f}%, "
            f"val   age={val_metrics['age_acc']*100:.1f}%"
        )

    if best_state is None:
        best_state = model.state_dict()

    torch.save(best_state, args.output)
    print(f"\nSaved fine-tuned checkpoint: {args.output}")


if __name__ == "__main__":
    main()
