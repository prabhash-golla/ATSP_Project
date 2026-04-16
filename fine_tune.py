import argparse
import os
import shutil
import subprocess


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune advanced models by heavily weighting custom Indian-accent recordings."
    )
    parser.add_argument(
        "--csvs",
        nargs="+",
        default=["ravdess_labels.csv", "commonvoice_india_gender.csv", "dataset_labels.csv"],
        help="CSV files to combine while fine-tuning.",
    )
    parser.add_argument(
        "--custom-csv",
        default="dataset_labels.csv",
        help="CSV path for your custom recordings.",
    )
    parser.add_argument(
        "--custom-weight",
        type=float,
        default=8.0,
        help="How strongly to prioritize your custom recordings while training.",
    )
    parser.add_argument(
        "--tune-sentiment",
        action="store_true",
        default=True,
        help="Tune sentiment model hyperparameters (enabled by default).",
    )
    parser.add_argument(
        "--tune-iterations",
        type=int,
        default=12,
        help="Random search trial count for sentiment tuning.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    train_script = os.path.join(os.path.dirname(__file__), "train_adv.py")
    cmd = [
        "python3",
        train_script,
        "--csvs",
        *args.csvs,
        "--custom-csv",
        args.custom_csv,
        "--custom-weight",
        str(args.custom_weight),
    ]
    if args.tune_sentiment:
        cmd.extend(["--tune-sentiment", "--tune-iterations", str(args.tune_iterations)])

    print("Running fine-tuning via train_adv.py...")
    print("Command:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    os.makedirs("finetuned_models", exist_ok=True)
    for filename in [
        "adv_gender_model.joblib",
        "adv_sentiment_model.joblib",
        "training_metadata.json",
    ]:
        src = os.path.join("advanced_models", filename)
        dst = os.path.join("finetuned_models", filename.replace("adv_", "finetuned_"))
        if filename == "training_metadata.json":
            dst = os.path.join("finetuned_models", filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)
        elif os.path.exists(dst):
            os.remove(dst)

    stale_age = os.path.join("finetuned_models", "finetuned_age_model.joblib")
    if os.path.exists(stale_age):
        os.remove(stale_age)

    print("Fine-tuned artifacts copied to finetuned_models/")


if __name__ == "__main__":
    main()