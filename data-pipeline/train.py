"""
train.py
--------
Trains a small PyTorch intent-classification model on the preprocessed data
and logs every experiment (hyperparameters, metrics, and the resulting model)
to MLflow so runs are comparable and reproducible.

Model: bag-of-embeddings classifier.
  tokens -> embedding lookup -> mean pool -> linear -> softmax over intents
This is intentionally lightweight (no external pretrained weights needed),
which keeps the whole pipeline runnable offline/inside a container in seconds,
while still exercising a real PyTorch training loop, exactly the same shape
of workflow you'd use to fine-tune a larger transformer.

Run:
    python preprocess.py      # once, to generate data/processed/*
    python train.py           # trains + logs to ./mlruns

View experiments:
    mlflow ui --backend-store-uri ./mlruns
"""

import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

DATA_DIR = Path(__file__).parent / "data" / "processed"
ARTIFACT_DIR = Path(__file__).parent.parent / "ml-service" / "model_artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Hyperparameters (tracked as MLflow params) ----
EMBED_DIM = 32
HIDDEN_DIM = 32
BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 1e-2
MAX_LEN = 16
SEED = 42

torch.manual_seed(SEED)


def load_json(path):
    with open(path) as f:
        return json.load(f)


class IntentDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: dict, max_len: int = MAX_LEN):
        self.texts = df["text"].tolist()
        self.labels = df["label_id"].tolist()
        self.vocab = vocab
        self.max_len = max_len

    def encode(self, text: str):
        ids = [self.vocab.get(tok, self.vocab["<unk>"]) for tok in text.split()]
        ids = ids[: self.max_len]
        ids = ids + [self.vocab["<pad>"]] * (self.max_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.encode(self.texts[idx]), torch.tensor(self.labels[idx], dtype=torch.long)


class IntentClassifier(nn.Module):
    """Simple bag-of-embeddings classifier."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)                 # (batch, seq_len, embed_dim)
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)  # mean-pool ignoring padding
        h = self.relu(self.fc1(pooled))
        h = self.dropout(h)
        return self.fc2(h)


def run_epoch(model, loader, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            if is_train:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.tolist())
            all_labels.extend(y.tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    return {"loss": avg_loss, "accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def main():
    vocab = load_json(DATA_DIR / "vocab.json")
    label_map = load_json(DATA_DIR / "label_map.json")
    id2label = label_map["id2label"]
    num_classes = len(id2label)

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    train_ds = IntentDataset(train_df, vocab)
    val_ds = IntentDataset(val_df, vocab)
    test_ds = IntentDataset(test_df, vocab)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    model = IntentClassifier(len(vocab), EMBED_DIM, HIDDEN_DIM, num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    mlflow.set_experiment("edxso-intent-classification")

    with mlflow.start_run(run_name="bag-of-embeddings-v1"):
        mlflow.log_params(
            {
                "embed_dim": EMBED_DIM,
                "hidden_dim": HIDDEN_DIM,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "max_len": MAX_LEN,
                "vocab_size": len(vocab),
                "num_classes": num_classes,
                "train_size": len(train_df),
                "val_size": len(val_df),
                "test_size": len(test_df),
            }
        )

        for epoch in range(1, EPOCHS + 1):
            train_metrics = run_epoch(model, train_loader, criterion, optimizer)
            val_metrics = run_epoch(model, val_loader, criterion)

            mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()}, step=epoch)
            mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()}, step=epoch)

            if epoch % 5 == 0 or epoch == EPOCHS:
                print(
                    f"[epoch {epoch:02d}] "
                    f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.3f} | "
                    f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.3f}"
                )

        # Final evaluation on held-out test set
        test_metrics = run_epoch(model, test_loader, criterion)
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        print(
            f"[test] loss={test_metrics['loss']:.4f} acc={test_metrics['accuracy']:.3f} "
            f"precision={test_metrics['precision']:.3f} recall={test_metrics['recall']:.3f} "
            f"f1={test_metrics['f1']:.3f}"
        )

        # Log the trained model to MLflow's model registry format.
        # We use the classic pickle serialization (not the newer pt2/export
        # tracer) since the pt2 tracer chokes on dynamic embedding-lookup
        # shapes for a model this small — pickle is the safer default here.
        sample_input, _ = train_ds[0]
        mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            input_example=sample_input.unsqueeze(0).numpy(),
        )

        # Also export a lightweight, self-contained bundle that the ml-service
        # container will load at startup (no MLflow runtime dependency needed there).
        torch.save(model.state_dict(), ARTIFACT_DIR / "model_state.pt")
        with open(ARTIFACT_DIR / "vocab.json", "w") as f:
            json.dump(vocab, f)
        with open(ARTIFACT_DIR / "label_map.json", "w") as f:
            json.dump(label_map, f)
        with open(ARTIFACT_DIR / "config.json", "w") as f:
            json.dump(
                {
                    "embed_dim": EMBED_DIM,
                    "hidden_dim": HIDDEN_DIM,
                    "max_len": MAX_LEN,
                    "vocab_size": len(vocab),
                    "num_classes": num_classes,
                },
                f,
            )

        print(f"[train] Model + tokenizer artifacts exported to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
