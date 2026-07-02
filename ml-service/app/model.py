"""
model.py
--------
Model definition for the intent classifier. This MUST stay structurally
identical to the architecture in data-pipeline/train.py, since we load the
raw state_dict (not a pickled full model) into this class at serving time.
"""

import torch
import torch.nn as nn


class IntentClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        emb = self.embedding(x)
        mask = (x != 0).unsqueeze(-1).float()
        pooled = (emb * mask).sum(1) / mask.sum(1).clamp(min=1)
        h = self.relu(self.fc1(pooled))
        h = self.dropout(h)
        return self.fc2(h)

    @torch.no_grad()
    def predict_logits(self, x):
        self.eval()
        return self.forward(x)
