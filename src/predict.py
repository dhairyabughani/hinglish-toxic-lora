"""Inference helper: loads the base model + trained LoRA adapter."""
from __future__ import annotations

from pathlib import Path

import torch
from peft import AutoPeftModelForSequenceClassification
from transformers import AutoTokenizer

from .data import clean_text


class ToxicityClassifier:
    def __init__(self, adapter_dir: str = "outputs/lora/adapter"):
        adapter_dir = str(Path(adapter_dir))
        self.tok = AutoTokenizer.from_pretrained(adapter_dir)
        self.model = AutoPeftModelForSequenceClassification.from_pretrained(adapter_dir)
        self.model.eval()
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def predict(self, texts: list[str], max_len: int = 128) -> list[dict]:
        enc = self.tok([clean_text(t) for t in texts], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        probs = torch.softmax(self.model(**enc).logits, dim=-1)
        results = []
        for row in probs:
            idx = int(row.argmax())
            results.append(
                {
                    "label": self.id2label[idx],
                    "confidence": round(float(row[idx]), 4),
                    "probabilities": {self.id2label[i]: round(float(p), 4) for i, p in enumerate(row)},
                }
            )
        return results
