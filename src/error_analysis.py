"""Error analysis: lists the most common mistakes from outputs/lora/test_predictions.csv

Usage: python -m src.error_analysis
"""
import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "outputs/lora/test_predictions.csv"
df = pd.read_csv(path)
wrong = df[df["label"] != df["pred"]]
print(f"Accuracy: {1 - len(wrong) / len(df):.3f}  ({len(wrong)} errors / {len(df)})\n")
print("Error types (true -> predicted):")
print(wrong.groupby(["label", "pred"]).size().sort_values(ascending=False).to_string(), "\n")
print("Sample errors:")
for _, r in wrong.sample(min(15, len(wrong)), random_state=0).iterrows():
    print(f"  true={r['label']:<10} pred={r['pred']:<10} | {r['text'][:110]}")
