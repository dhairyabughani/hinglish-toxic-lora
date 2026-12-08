"""Classical baseline: TF-IDF (word + char n-grams) + Linear SVM.

Usage: python -m src.train_baseline --data data/dataset.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import mlflow
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.svm import LinearSVC

from .data import load_csv, make_splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--out", default="outputs/baseline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--label-col", default="label")
    args = ap.parse_args()

    df = load_csv(args.data, args.text_col, args.label_col)
    train, val, test = make_splits(df, seed=args.seed)

    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)  # robust to Hinglish spelling variants
    Xtr = hstack([word.fit_transform(train.text), char.fit_transform(train.text)])
    Xte = hstack([word.transform(test.text), char.transform(test.text)])

    clf = LinearSVC(class_weight="balanced")
    clf.fit(Xtr, train.label)
    pred = clf.predict(Xte)

    macro_f1 = f1_score(test.label, pred, average="macro")
    print(classification_report(test.label, pred, digits=3))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"word": word, "char": char, "clf": clf}, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps({"macro_f1": macro_f1, "n_test": len(test)}, indent=2))

    mlflow.set_experiment("hinglish-toxicity")
    with mlflow.start_run(run_name="tfidf-svm-baseline"):
        mlflow.log_params({"model": "tfidf+linearsvc", "seed": args.seed})
        mlflow.log_metric("test_macro_f1", macro_f1)
    print(f"Baseline macro-F1: {macro_f1:.4f}")


if __name__ == "__main__":
    main()
