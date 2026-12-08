# Data

`sample_hinglish.csv` is a **tiny hand-written file (20 rows)** used only for smoke tests and CI. It is far too small to produce meaningful metrics.

## Use a real dataset
Training needs a CSV with a text column and a label column. `src/prepare_dataset.py` merges raw CSVs into `data/dataset.csv` (columns `text,label`), removes duplicates and can cap the size:

```bash
python -m src.prepare_dataset --inputs raw/train.csv raw/val.csv raw/test.csv \
       --text-col <text column> --label-col <label column> --max-rows 30000
```
Use `--label-map 0=non_toxic 1=toxic` to give classes readable names.

## Datasets I looked at (checked in Dec 2026, verify before you rely on them)

| Dataset | What it is | Licence | Notes |
|---|---|---|---|
| [`pankajbiswas6/prism-hinglish-hate-speech`](https://huggingface.co/datasets/pankajbiswas6/prism-hinglish-hate-speech) (Hugging Face) | Hinglish hate-speech, 10K-100K rows, files `data/train.csv`, `val.csv`, `test.csv` | MIT (per the repo metadata) | **Recommended starting point (free).** I could not read its dataset card, so open it and check the columns, label meaning, data source, whether the text is Romanised and the class balance before you train. |
| HinGHate (IEEE DataPort, DOI 10.21227/7ye1-4489) | 248,129 records (136,680 unique texts), YouTube and Reddit, binary hate / non-hate | CC BY 4.0 | Needs an IEEE DataPort subscription, so not free. |
| `md-nishat-008/Code-Mixed-Offensive-Language-Detection-Dataset` (Hugging Face) | 100,000 rows, labels `NOT` / `OFF` | CC BY-NC-ND 4.0 | Bangla-English-Hindi mix with Devanagari text, so not pure Hinglish. Non-commercial, no derivatives. |
| `Yugrathee28/Hinglish-dataset` (Hugging Face) | 5,000-row teaser of a commercial dataset | Research and evaluation only | Prohibits training models beyond research and redistribution. Not recommended for a public portfolio project. |

Whatever you choose, **do not commit the dataset to GitHub** (`data/dataset.csv` is git-ignored). Describe where it comes from, its size, class balance and licence in the main README instead.
