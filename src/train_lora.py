"""Fine-tune a multilingual transformer with LoRA (PEFT) for Hinglish toxicity detection.

Usage:
  python -m src.train_lora --data data/dataset.csv --epochs 4
Only ~1% of parameters are trained (LoRA adapters + classifier head).
"""
import argparse
import json
from pathlib import Path

import mlflow
import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from .data import load_csv, make_splits

# LoRA target module names differ per architecture
TARGET_MODULES = {
    "distilbert": ["q_lin", "v_lin"],
    "xlm-roberta": ["query", "value"],
    "bert": ["query", "value"],
}


def lora_targets(model_name: str) -> list[str]:
    for key, mods in TARGET_MODULES.items():
        if key in model_name.lower():
            return mods
    return ["query", "value"]


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {"macro_precision": p, "macro_recall": r, "macro_f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--model", default="distilbert-base-multilingual-cased")
    ap.add_argument("--out", default="outputs/lora")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    args = ap.parse_args()

    df = load_csv(args.data, args.text_col, args.label_col)
    labels = sorted(df["label"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    df["label"] = df["label"].map(label2id)
    train, val, test = make_splits(df, seed=args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=id2label, label2id=label2id
    )
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.r,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=lora_targets(args.model),
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    ds = {name: TextDataset(d.text, d.label, tok, args.max_len) for name, d in [("train", train), ("val", val), ("test", test)]}

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.lr,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        seed=args.seed,
        report_to="none",  # we log to MLflow manually below
        logging_steps=20,
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds["train"],
        eval_dataset=ds["val"],
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )

    mlflow.set_experiment("hinglish-toxicity")
    with mlflow.start_run(run_name=f"lora-{args.model.split('/')[-1]}"):
        mlflow.log_params({**vars(args), "trainable_params": trainable, "total_params": total})
        trainer.train()

        pred_out = trainer.predict(ds["test"])
        preds = np.argmax(pred_out.predictions, axis=-1)
        y = pred_out.label_ids
        macro_f1 = f1_score(y, preds, average="macro")
        mlflow.log_metric("test_macro_f1", macro_f1)

        names = [str(id2label[i]) for i in range(len(labels))]
        report = classification_report(y, preds, target_names=names, digits=3, output_dict=True)
        print(classification_report(y, preds, target_names=names, digits=3))

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out / "adapter")
        tok.save_pretrained(out / "adapter")
        (out / "adapter" / "base_model.txt").write_text(args.model)
        (out / "metrics.json").write_text(
            json.dumps(
                {
                    "macro_f1": macro_f1,
                    "trainable_params": trainable,
                    "total_params": total,
                    "confusion_matrix": confusion_matrix(y, preds).tolist(),
                    "report": report,
                },
                indent=2,
            )
        )
        # save test predictions for error analysis
        test_out = test.copy()
        test_out["pred"] = [id2label[int(p)] for p in preds]
        test_out["label"] = [id2label[int(l)] for l in test_out["label"]]
        test_out.to_csv(out / "test_predictions.csv", index=False)
        mlflow.log_artifact(str(out / "metrics.json"))
    print(f"LoRA macro-F1: {macro_f1:.4f}  (trainable {trainable:,} / {total:,} params)")


if __name__ == "__main__":
    main()
