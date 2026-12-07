# 🛡️ Hinglish Toxic Comment Detection: LoRA Fine-Tuning + MLOps

Detects toxic / abusive comments written in **Hinglish** (Romanised Hindi mixed with English), a setting where most English-only models struggle because of spelling variation (`bekaar`, `bekar`, `bekaaar`) and code-mixing.

The project compares a **classical baseline** (TF-IDF + Linear SVM) against a **multilingual transformer fine-tuned with LoRA** (parameter-efficient fine-tuning, ~1% of weights trained), tracks experiments with **MLflow**, and serves the model through a **Dockerized FastAPI** service.

```
CSV -> clean_text -> stratified split (same seed for both models)
        ├── TF-IDF (word + char n-grams) + LinearSVC ──────┐
        └── DistilBERT-multilingual + LoRA adapters ───────┼─> macro-F1 / confusion matrix / error analysis
                                                           └─> MLflow tracking -> FastAPI -> Docker
```

## Features
- Hinglish-aware preprocessing (URL/user masking, elongated-character squeezing)
- Baseline with **character n-grams** to handle spelling variants
- **LoRA/PEFT** fine-tuning (`peft`) on `distilbert-base-multilingual-cased` (swap to `xlm-roberta-base` via `--model`)
- **MLflow** experiment tracking (params, metrics, artifacts)
- Metrics: macro precision / recall / F1, confusion matrix, per-class report
- **Error analysis** script to inspect mistakes
- **FastAPI** inference service + **Docker**
- Unit tests (`pytest`)

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data
Put your dataset at `data/dataset.csv` with columns `text,label`. See [`data/README.md`](data/README.md) for how to get one. A 20-row `sample_hinglish.csv` is included **only for smoke tests**.

## Train & evaluate
```bash
# 1) baseline
python -m src.train_baseline --data data/dataset.csv

# 2) LoRA fine-tuning (a GPU such as Colab/Kaggle T4 is recommended)
python -m src.train_lora --data data/dataset.csv --epochs 4 --r 16

# 3) inspect mistakes
python -m src.error_analysis

# 4) view experiments
mlflow ui          # http://localhost:5000
```

Quick smoke test on the sample file: `python -m src.train_baseline --data data/sample_hinglish.csv`

## Results
> Fill in with **your own** numbers after training on your dataset. Do not copy numbers from elsewhere.

| Model | Macro-F1 | Trainable params |
|-------|----------|------------------|
| TF-IDF + LinearSVC | | n/a |
| DistilBERT-multilingual + LoRA (r=16) | | |

Dataset: _name, size, class balance, licence_ · Split: 70/15/15 stratified, seed 42

## Serve
```bash
uvicorn src.api:app --port 8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"texts": ["tu bahut accha hai", "chup kar bewakoof"]}'
```

### Docker
```bash
# after training, so outputs/lora/adapter exists
docker build -t hinglish-toxic .
docker run -p 8000:8000 hinglish-toxic
```

## Deploy
The adapter is small (a few MB), so it deploys easily on Hugging Face Spaces (Docker SDK), Render or any free-tier VM.

## Structure
```
src/
  data.py            # loading, cleaning, splitting
  train_baseline.py  # TF-IDF + SVM
  train_lora.py      # LoRA fine-tuning + MLflow
  predict.py         # inference wrapper
  api.py             # FastAPI service
  error_analysis.py
tests/
```

## Limitations / ethics
- Toxicity labels are subjective and datasets carry annotator bias; the model can over-flag dialect or reclaimed slang
- Not for fully automated moderation, so keep a human in the loop
- Possible extensions: multi-label toxicity, threshold tuning, Devanagari + Roman script support, distillation
