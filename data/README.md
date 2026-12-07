# Data

`sample_hinglish.csv` is a **tiny hand-written file (20 rows)** used only for smoke tests and CI.
It is far too small to produce meaningful metrics.

## Use a real dataset
Download a Hinglish toxicity / hate-speech / offensive-language dataset, convert it to a CSV with two columns, and save it as `data/dataset.csv`:

| column | meaning |
|--------|---------|
| `text` | the comment / tweet |
| `label` | class name or id (e.g. `toxic` / `non_toxic`, or multi-class) |

Where to look (check the licence/terms before using or redistributing, and **do not commit large or restricted datasets to GitHub**; add instructions to download instead):
- HASOC shared-task datasets (they include Hinglish tracks)
- Kaggle / Hugging Face Hub: search for "Hinglish hate speech", "Hinglish offensive", "code-mixed toxicity"

Then update the dataset name, size, class balance and licence in the main README.
