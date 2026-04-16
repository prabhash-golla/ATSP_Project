import argparse
import os

import pandas as pd


def normalize_gender(value):
    text = str(value).strip().lower()
    if text in {"m", "male", "man", "boy"}:
        return "Male"
    if text in {"f", "female", "woman", "girl"}:
        return "Female"
    return None


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare Common Voice (en-IN or other locale) metadata as a gender training CSV. "
            "Expected files: validated.tsv + clips/"
        )
    )
    parser.add_argument(
        "--commonvoice-root",
        required=True,
        help="Path to extracted Common Voice locale folder.",
    )
    parser.add_argument(
        "--output-csv",
        default="commonvoice_india_gender.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--default-sentiment",
        default="Neutral",
        help="Sentiment label to assign for Common Voice rows.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tsv_path = os.path.join(args.commonvoice_root, "validated.tsv")
    clips_dir = os.path.join(args.commonvoice_root, "clips")

    if not os.path.exists(tsv_path):
        raise FileNotFoundError(f"validated.tsv not found at: {tsv_path}")
    if not os.path.exists(clips_dir):
        raise FileNotFoundError(f"clips directory not found at: {clips_dir}")

    df = pd.read_csv(tsv_path, sep="\t")
    if "path" not in df.columns or "gender" not in df.columns:
        raise ValueError("validated.tsv must include 'path' and 'gender' columns")

    records = []
    for _, row in df.iterrows():
        gender = normalize_gender(row.get("gender"))
        clip_name = row.get("path")
        if not gender or not isinstance(clip_name, str):
            continue

        audio_path = os.path.join(clips_dir, clip_name)
        if not os.path.exists(audio_path):
            continue

        records.append(
            {
                "filename": os.path.basename(audio_path),
                "filepath": audio_path,
                "gender": gender,
                "sentiment": args.default_sentiment,
            }
        )

    out = pd.DataFrame(records)
    out.to_csv(args.output_csv, index=False)
    print(f"Created {args.output_csv} with {len(out)} rows")


if __name__ == "__main__":
    main()
