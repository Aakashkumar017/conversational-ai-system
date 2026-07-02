"""
preprocess.py
--------------
Data preprocessing script for the intent-classification fine-tuning pipeline.

What it does:
1. Loads the raw labeled conversation data (data/intents.csv).
2. Cleans the text (lowercasing, punctuation stripping, whitespace normalization).
3. Encodes labels into integer ids and saves the label map.
4. Splits into train / validation / test sets (stratified).
5. Builds a simple vocabulary (word -> index) from the training split only,
   to avoid leaking validation/test tokens into "training".
6. Saves everything to data/processed/ so train.py can consume it directly.

Run:
    python preprocess.py
"""

import json
import re
import string
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DATA_PATH = Path(__file__).parent / "data" / "intents.csv"
OUT_DIR = Path(__file__).parent / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
MIN_WORD_FREQ = 1  # keep every token that appears at least this many times in train


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace."""
    text = text.lower().strip()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_vocab(texts, min_freq: int = MIN_WORD_FREQ):
    """Build a word -> index vocabulary from a list of cleaned texts."""
    freq = {}
    for t in texts:
        for tok in t.split():
            freq[tok] = freq.get(tok, 0) + 1

    # reserve 0 for padding, 1 for unknown tokens
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, count in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
        if count >= min_freq:
            vocab[tok] = len(vocab)
    return vocab


def main():
    print(f"[preprocess] Loading raw data from {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH)
    df = df.dropna(subset=["text", "intent"]).drop_duplicates()
    df["text"] = df["text"].astype(str).apply(clean_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    # Encode labels
    labels = sorted(df["intent"].unique())
    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}
    df["label_id"] = df["intent"].map(label2id)

    print(f"[preprocess] {len(df)} examples across {len(labels)} intents: {labels}")

    # Stratified split: 70% train, 15% val, 15% test
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=RANDOM_SEED, stratify=df["label_id"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=RANDOM_SEED, stratify=temp_df["label_id"]
    )

    print(f"[preprocess] train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    # Build vocab only from training data
    vocab = build_vocab(train_df["text"].tolist())
    print(f"[preprocess] vocab size = {len(vocab)}")

    # Persist artifacts
    train_df.to_csv(OUT_DIR / "train.csv", index=False)
    val_df.to_csv(OUT_DIR / "val.csv", index=False)
    test_df.to_csv(OUT_DIR / "test.csv", index=False)

    with open(OUT_DIR / "vocab.json", "w") as f:
        json.dump(vocab, f, indent=2)

    with open(OUT_DIR / "label_map.json", "w") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, indent=2)

    print(f"[preprocess] Done. Artifacts written to {OUT_DIR}")


if __name__ == "__main__":
    main()
