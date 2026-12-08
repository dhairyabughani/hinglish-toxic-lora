"""ONNX Runtime inference. Needs no torch / transformers, so it fits in a small instance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .text import clean_text


class OnnxToxicityClassifier:
    def __init__(self, model_dir: str = "onnx_model", max_len: int = 128):
        d = Path(model_dir)
        meta = json.loads((d / "labels.json").read_text())
        self.labels = meta["labels"]

        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_len)
        self.tok.enable_padding(pad_id=meta["pad_id"], pad_token=meta["pad_token"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # small instances have a fraction of a CPU
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False  # keeps memory from growing after big batches
        self.session = ort.InferenceSession(str(d / "model.onnx"), opts, providers=["CPUExecutionProvider"])

    def predict(self, texts: list[str], batch_size: int = 4) -> list[dict]:
        # Small chunks keep peak memory low on a 512 MB instance.
        return [r for i in range(0, len(texts), batch_size) for r in self._predict_chunk(texts[i : i + batch_size])]

    def _predict_chunk(self, texts: list[str]) -> list[dict]:
        enc = self.tok.encode_batch([clean_text(t) for t in texts])
        feeds = {
            "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
            "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
        }
        logits = self.session.run(["logits"], feeds)[0]
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp / exp.sum(axis=-1, keepdims=True)
        results = []
        for row in probs:
            idx = int(row.argmax())
            results.append(
                {
                    "label": self.labels[idx],
                    "confidence": round(float(row[idx]), 4),
                    "probabilities": {self.labels[i]: round(float(p), 4) for i, p in enumerate(row)},
                }
            )
        return results
