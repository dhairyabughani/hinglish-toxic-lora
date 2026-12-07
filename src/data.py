"""Data loading + light text normalisation for Hinglish (Romanised Hindi + English)."""
from __future__ import annotations

import re

import pandas as pd
from sklearn.model_selection import train_test_split

_URL = re.compile(r"https?://\S+|www\.\S+")
_USER = re.compile(r"@\w+")
_REPEAT = re.compile(r"(.)\1{2,}")  # soooo -> soo
_SPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Normalise noisy social-media text without destroying Hinglish spelling variants."""
    text = str(text).lower()
    text = _URL.sub(" <url> ", text)
    text = _USER.sub(" <user> ", text)
    text = _REPEAT.sub(r"\1\1", text)
    return _SPACE.sub(" ", text).strip()


def load_csv(path: str, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    df = pd.read_csv(path)
    if text_col not in df or label_col not in df:
        raise ValueError(f"CSV must contain '{text_col}' and '{label_col}' columns, found {list(df.columns)}")
    df = df[[text_col, label_col]].dropna().rename(columns={text_col: "text", label_col: "label"})
    if pd.api.types.is_float_dtype(df["label"]) and (df["label"] % 1 == 0).all():
        df["label"] = df["label"].astype(int)  # 1.0 -> 1
    df["label"] = df["label"].astype(str)  # labels are always strings downstream (HF config friendly)
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df


def make_splits(df: pd.DataFrame, seed: int = 42, test_size: float = 0.15, val_size: float = 0.15):
    """Stratified train/val/test split. Same seed => same split for baseline and LoRA (fair comparison)."""
    train_val, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=seed)
    rel_val = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=rel_val, stratify=train_val["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
