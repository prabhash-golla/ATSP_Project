# Speech Profile Project (Gender + Emotion)

This project is designed for an Advanced Speech Processing course and focuses on high practical accuracy for:
- Gender prediction
- Emotion prediction

Age prediction is supported only in the custom voice model flow.

The training flow uses public datasets plus your own recorded voices for fine-tuning in Indian conditions.

## Online Datasets You Can Use

1. Emotion dataset (recommended):
https://zenodo.org/record/1188976

2. Indian-accent gender dataset (recommended):
https://commonvoice.mozilla.org/en/datasets

Choose locale en-IN (English, India), download it, and extract it.

3. Custom dataset:
Use your collected recordings in custom_voice_data and labels in dataset_labels.csv.

## Why Two Public Datasets

- RAVDESS gives strong supervised emotion labels.
- Common Voice en-IN gives large Indian-accent speaker coverage for gender.
- Your custom data gets higher weight during training so the final model adapts to your environment.

## Install

Linux system dependency:

```bash
sudo apt-get update && sudo apt-get install -y libportaudio2
```

Python dependencies:

```bash
python3 -m pip install -r requirements.txt
```

## Step-by-Step Workflow

### 1) Prepare RAVDESS labels

Keep RAVDESS audio under ravdess_data/Actor_01 ... Actor_24 and run:

```bash
python3 prep_ravdess.py
```

This creates ravdess_labels.csv.

### 2) Prepare Common Voice en-IN labels for gender

After extracting Common Voice locale files, run:

```bash
python3 prep_commonvoice_gender.py --commonvoice-root /path/to/cv-corpus-locale/en
```

This creates commonvoice_india_gender.csv.

### 3) Record and label your custom data

```bash
python3 record_data.py
```

This updates dataset_labels.csv and stores clips in custom_voice_data/.

### 3.1) Train custom-only model (includes age)

```bash
python3 train_custom_voice.py
```

This creates custom-only age/gender/sentiment models in custom_models/.

### 4) Train advanced models (gender + sentiment)

```bash
python3 train_adv.py --csvs ravdess_labels.csv commonvoice_india_gender.csv dataset_labels.csv --custom-csv dataset_labels.csv --custom-weight 4.0
```

Note: RAVDESS has no age labels. The advanced model trains only gender and sentiment.

### 5) Fine-tune strongly on your custom voice set

```bash
python3 fine_tune.py --csvs ravdess_labels.csv commonvoice_india_gender.csv dataset_labels.csv --custom-csv dataset_labels.csv --custom-weight 8.0
```

The fine-tuned model copies are saved in finetuned_models/.

To enable sentiment hyperparameter search explicitly:

```bash
python3 fine_tune.py --csvs ravdess_labels.csv commonvoice_india_gender.csv dataset_labels.csv --custom-csv dataset_labels.csv --custom-weight 8.0 --tune-sentiment --tune-iterations 12
```

If tuned sentiment underperforms on holdout, the pipeline auto-selects the stronger baseline model.

### 6) Run live prediction

```bash
python3 predict_adv.py
```

It predicts gender and sentiment.

For custom-only prediction with age:

```bash
python3 predict_voice.py
```

For Svarah fine-tuned checkpoint prediction (gender + age-group):

```bash
python3 predict_svarah_live.py --weights svarah_model_finetuned_custom.pth
```

You can also test a file directly:

```bash
python3 predict_svarah_live.py --weights svarah_model_finetuned_custom.pth --audio-file custom_voice_data/sample_4ebfa095.wav
```

## Final Model Files

Main trained artifacts:
- advanced_models/adv_gender_model.joblib
- advanced_models/adv_sentiment_model.joblib
- advanced_models/training_metadata.json

Fine-tuned copies:
- finetuned_models/finetuned_gender_model.joblib
- finetuned_models/finetuned_sentiment_model.joblib
- finetuned_models/training_metadata.json

Custom-only models (includes age):
- custom_models/custom_age_model.joblib
- custom_models/custom_gender_model.joblib
- custom_models/custom_sentiment_model.joblib

## Accuracy Notes

- Best accuracy usually comes from gender + emotion first, age optional.
- Keep emotion labels consistent across all datasets.
- Add more custom samples for each target class and speaker condition (room, mic distance, noise).
- If your custom data is small, increase custom-weight in train_adv.py or fine_tune.py.

---