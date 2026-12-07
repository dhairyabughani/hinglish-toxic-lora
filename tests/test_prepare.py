import pandas as pd

from src.data import load_csv
from src.prepare_dataset import parse_label_map, prepare


def _write(tmp_path, name, rows):
    p = tmp_path / name
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p)


def test_load_csv_custom_columns_and_string_labels(tmp_path):
    p = _write(tmp_path, "a.csv", {"comment": ["acha hai", "bakwas hai", "mast"], "hate": [0.0, 1.0, 0.0]})
    df = load_csv(p, "comment", "hate")
    assert list(df.columns) == ["text", "label"]
    assert set(df["label"]) == {"0", "1"}  # float 0.0 -> "0", always strings


def test_prepare_merges_dedups_and_caps(tmp_path):
    a = _write(tmp_path, "a.csv", {"text": [f"t{i}" for i in range(40)], "label": [i % 2 for i in range(40)]})
    b = _write(tmp_path, "b.csv", {"text": ["t0", "t1", "new"], "label": [0, 1, 1]})  # t0,t1 are duplicates
    df = prepare([a, b], max_rows=20, seed=1)
    assert len(df) == 20
    assert set(df["label"]) == {"0", "1"}
    full = prepare([a, b])
    assert len(full) == 41  # 40 unique + "new"


def test_label_map(tmp_path):
    a = _write(tmp_path, "a.csv", {"text": ["x", "y"], "label": [0, 1]})
    df = prepare([a], label_map=parse_label_map(["0=non_toxic", "1=toxic"]))
    assert set(df["label"]) == {"non_toxic", "toxic"}
