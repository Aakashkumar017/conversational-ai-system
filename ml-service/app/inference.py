"""
inference.py
------------
Loads the trained intent-classification artifacts (produced by
data-pipeline/train.py) and exposes a single `predict(text)` function used
by the FastAPI app in main.py.

Also contains a tiny canned-response generator so the service demonstrates
both objectives from the assignment:
  1. Intent classification (the actual ML model)
  2. Contextual response generation (a template layer keyed off the
     predicted intent + confidence)
"""

import json
import re
import string
from pathlib import Path

import torch

from .model import IntentClassifier

ARTIFACT_DIR = Path(__file__).parent.parent / "model_artifacts"

CONFIDENCE_THRESHOLD = 0.35  # below this, fall back to a clarifying response

RESPONSE_TEMPLATES = {
    "greeting": "Hey! I'm the Edxso assistant — how can I help you today?",
    "goodbye": "Thanks for chatting — have a great day!",
    "order_status": "I can help with that. Could you share your order ID so I can look up the status?",
    "complaint": "I'm sorry to hear that. I've logged your complaint and a support specialist will follow up shortly.",
    "product_info": "Happy to help! Which product would you like details on — specs, materials, or sizing?",
    "pricing": "Let me pull up pricing for you. Could you tell me which item or plan you're asking about?",
    "support_request": "I can get you help with that. Could you describe the issue in a bit more detail?",
    "thanks": "You're very welcome! Let me know if there's anything else you need.",
    "fallback": "I'm not fully sure I understood that — could you rephrase your question?",
}


def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class IntentEngine:
    """Loads model + vocab once and serves predictions."""

    def __init__(self, artifact_dir: Path = ARTIFACT_DIR):
        with open(artifact_dir / "config.json") as f:
            self.config = json.load(f)
        with open(artifact_dir / "vocab.json") as f:
            self.vocab = json.load(f)
        with open(artifact_dir / "label_map.json") as f:
            label_map = json.load(f)
            self.id2label = {int(k): v for k, v in label_map["id2label"].items()}

        self.max_len = self.config["max_len"]

        self.model = IntentClassifier(
            vocab_size=self.config["vocab_size"],
            embed_dim=self.config["embed_dim"],
            hidden_dim=self.config["hidden_dim"],
            num_classes=self.config["num_classes"],
        )
        state_dict = torch.load(artifact_dir / "model_state.pt", map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def encode(self, text: str) -> torch.Tensor:
        tokens = clean_text(text).split()
        ids = [self.vocab.get(tok, self.vocab["<unk>"]) for tok in tokens][: self.max_len]
        ids = ids + [self.vocab["<pad>"]] * (self.max_len - len(ids))
        return torch.tensor([ids], dtype=torch.long)  # batch of 1

    def predict(self, text: str) -> dict:
        x = self.encode(text)
        with torch.no_grad():
            logits = self.model.predict_logits(x)
            probs = torch.softmax(logits, dim=1).squeeze(0)

        top_prob, top_idx = torch.max(probs, dim=0)
        intent = self.id2label[int(top_idx.item())]
        confidence = float(top_prob.item())

        if confidence < CONFIDENCE_THRESHOLD:
            intent = "fallback"

        response = RESPONSE_TEMPLATES.get(intent, RESPONSE_TEMPLATES["fallback"])

        all_scores = {
            self.id2label[i]: round(float(p), 4) for i, p in enumerate(probs.tolist())
        }

        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "response": response,
            "scores": all_scores,
        }


# Singleton engine instance, loaded once when the module/app starts.
engine = IntentEngine()
