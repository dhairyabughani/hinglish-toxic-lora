"""Merge the LoRA adapter into the base model, export to ONNX and quantize to int8.

Usage: python scripts/export_onnx.py --adapter outputs/lora/adapter --out onnx_model
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.text import clean_text  # noqa: E402

SAMPLES = [
    "tu bahut accha hai",
    "chup kar bewakoof",
    "you are a wonderful person",
    "तुम बहुत अच्छे हो",
    "check this out https://example.com @user sooooo good " * 20,  # long: tests truncation
]


class LogitsOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def check_adapter(adapter: Path) -> None:
    """Fail loudly if the trained weights are incomplete: missing heads would be silently random."""
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file() or weights.stat().st_size < 10_000:
        sys.exit(f"ERROR: {weights} is missing (or is only a Git LFS pointer). Commit the trained adapter.")
    keys = list(load_file(str(weights)))
    needed = ["lora_A", "lora_B", ".classifier."]
    if "distilbert" in " ".join(keys):
        needed.append(".pre_classifier.")
    missing = [n for n in needed if not any(n in k for k in keys)]
    if missing:
        sys.exit(f"ERROR: adapter has no weights for {missing}. Re-save the adapter from training.")


def run(path: Path, enc) -> np.ndarray:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(["logits"], {k: enc[k].numpy() for k in ("input_ids", "attention_mask")})[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="outputs/lora/adapter")
    ap.add_argument("--base", help="base model; default: read from the adapter folder")
    ap.add_argument("--out", default="onnx_model")
    ap.add_argument("--labels", nargs="+", default=["non_toxic", "toxic"], help="in class-id order (0, 1, ...)")
    args = ap.parse_args()

    adapter, out = Path(args.adapter), Path(args.out)
    check_adapter(adapter)
    base_txt = adapter / "base_model.txt"
    base_name = args.base or (
        base_txt.read_text().strip()
        if base_txt.is_file()
        else json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
    )

    tok = AutoTokenizer.from_pretrained(str(adapter))
    base = AutoModelForSequenceClassification.from_pretrained(
        base_name, num_labels=len(args.labels), attn_implementation="eager"
    )
    model = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    wrapper = LogitsOnly(model).eval()

    out.mkdir(parents=True, exist_ok=True)
    enc = tok([clean_text(t) for t in SAMPLES], truncation=True, max_length=128, padding=True, return_tensors="pt")
    with torch.no_grad():
        expected = wrapper(enc["input_ids"], enc["attention_mask"]).numpy()

    with tempfile.TemporaryDirectory() as tmp:
        fp32 = Path(tmp) / "model_fp32.onnx"
        axes = {0: "batch", 1: "seq"}
        torch.onnx.export(
            wrapper,
            (enc["input_ids"], enc["attention_mask"]),
            str(fp32),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        diff = float(np.abs(run(fp32, enc) - expected).max())
        print(f"fp32 ONNX vs PyTorch: max logit difference {diff:.6f}")
        if diff > 1e-3:
            sys.exit("ERROR: ONNX export does not match the PyTorch model.")
        quantize_dynamic(fp32, out / "model.onnx", weight_type=QuantType.QInt8)

    got = run(out / "model.onnx", enc)
    agree = int((got.argmax(-1) == expected.argmax(-1)).sum())
    print(f"int8 ONNX vs PyTorch: {agree}/{len(SAMPLES)} sample labels agree")
    print(f"int8 model size: {(out / 'model.onnx').stat().st_size / 1e6:.0f} MB")

    tok.backend_tokenizer.save(str(out / "tokenizer.json"))
    (out / "labels.json").write_text(
        json.dumps({"labels": args.labels, "pad_id": tok.pad_token_id, "pad_token": tok.pad_token})
    )
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
