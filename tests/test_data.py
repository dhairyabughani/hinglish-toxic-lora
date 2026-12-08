from src.data import clean_text, load_csv, make_splits


def test_clean_text():
    out = clean_text("Yaaaaar!!! check https://x.com/abc @rahul sooooo gud")
    assert "<url>" in out and "<user>" in out
    assert "yaaaaar" not in out
    assert out == out.lower()


def test_sample_loads_and_splits():
    df = load_csv("data/sample_hinglish.csv")
    train, val, test = make_splits(df, seed=1, test_size=0.2, val_size=0.2)
    assert len(train) + len(val) + len(test) == len(df)
    assert set(train.label) == set(df.label)
