"""Merge one or more raw CSV files into a single data/dataset.csv with columns text,label.

Examples:
  python -m src.prepare_dataset --inputs raw/train.csv raw/val.csv raw/test.csv --text-col text --label-col label
  python -m src.prepare_dataset --inputs raw/all.csv --text-col comment --label-col hate \
        --label-map 0=non_toxic 1=toxic --max-rows 20000
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def prepare(inputs, text_col="text", label_col="label", label_map=None, max_rows=None, seed=42) -> pd.DataFrame:
    frames = []
    for path in inputs:
        df = pd.read_csv(path)
        if text_col not in df or label_col not in df:
            raise ValueError(f"{path}: expected columns '{text_col}' and '{label_col}', found {list(df.columns)}")
        frames.append(df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"}))
    df = pd.concat(frames, ignore_index=True).dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].drop_duplicates(subset="text").reset_index(drop=True)

    if pd.api.types.is_float_dtype(df["label"]) and (df["label"] % 1 == 0).all():
        df["label"] = df["label"].astype(int)
    df["label"] = df["label"].astype(str)
    if label_map:
        df["label"] = df["label"].map(lambda v: label_map.get(v, v))

    if max_rows and len(df) > max_rows:  # stratified cap so training fits the time budget
        df, _ = train_test_split(df, train_size=max_rows, stratify=df["label"], random_state=seed)
        df = df.reset_index(drop=True)
    return df


def parse_label_map(items):
    out = {}
    for item in items or []:
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--label-map", nargs="*", help="e.g. 0=non_toxic 1=toxic")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--out", default="data/dataset.csv")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = prepare(args.inputs, args.text_col, args.label_col, parse_label_map(args.label_map), args.max_rows, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df):,} rows to {args.out}")
    print("Class distribution:")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
