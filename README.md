# Hindi-English Toxic Comment Detection: LoRA Fine-Tuning + MLOps

Detects toxic / abusive comments in **Hindi, Hinglish (Romanised Hindi mixed with English) and English** text.
Code-mixed text is hard for English-only models because of spelling variation (`bekaar`, `bekar`, `bekaaar`)
and mixed scripts.

The project compares a **classical baseline** (TF-IDF + Linear SVM) against a **multilingual transformer
fine-tuned with LoRA** (parameter-efficient fine-tuning, only 0.65% of the weights trained), tracks experiments
with **MLflow**, and serves the model through a **Dockerized FastAPI** service.

> **Honest summary of the results:** LoRA reached the same score as the baseline (0.706 vs 0.704 macro-F1), so
> this project does not show that LoRA is more accurate. It shows that a multilingual model can be adapted by
> training under 1% of its parameters. The dataset turned out to be mostly Devanagari Hindi and English, with
> only about 11% Roman Hinglish, and the model is weakest on exactly that part. See [Results](#results) and
> [Limitations](#limitations).

```
CSV -> clean_text -> stratified split (same seed for both models)
        ├── TF-IDF (word + char n-grams) + LinearSVC ──────┐
        └── DistilBERT-multilingual + LoRA adapters ───────┼─> macro-F1 / confusion matrix / error analysis
                                                           └─> MLflow tracking -> FastAPI -> Docker
```

## Features
- Text preprocessing (URL/user masking, elongated-character squeezing)
- Baseline with **character n-grams** to handle spelling variants
- **LoRA/PEFT** fine-tuning (`peft`) on `distilbert-base-multilingual-cased` (swap to `xlm-roberta-base` via `--model`)
- **MLflow** experiment tracking (params, metrics, artifacts)
- Metrics: macro precision / recall / F1, confusion matrix, per-class report
- **Error analysis** and a per-script breakdown (Devanagari / Roman Hinglish / English)
- **FastAPI** inference service + **Docker**
- Unit tests (`pytest`)

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data
Training uses `data/dataset.csv` (columns `text,label`; 0 = non-toxic, 1 = toxic). Build it from any raw CSV with
`python -m src.prepare_dataset` (see [`data/README.md`](data/README.md) for dataset options and licences).
A 20-row `sample_hinglish.csv` is included **only for smoke tests**.

- Dataset used: **[dataset name from the Hugging Face card]**, licence: **[licence from the card]**
- Size: **[total rows]**, split 70/15/15 stratified, seed 42. The test set has 4,426 samples
  (2,370 non-toxic, 2,056 toxic).

**Easiest way to reproduce:** open `notebooks/colab_train.ipynb` in Google Colab (GPU runtime). It downloads the
dataset, trains both models and exports the metrics.

### What the data actually contains
The data is a **mix of scripts**, not clean Roman Hinglish. Estimated on the test set with
`scripts/analyze_predictions.py` (a simple script-based heuristic, so the shares are approximate):

| Segment | Share of test set | Macro-F1 | Toxic recall |
|---------|-------------------|----------|--------------|
| Devanagari Hindi | ~34% | 0.59 | 0.44 |
| English | ~55% | 0.78 | 0.78 |
| Roman Hinglish | ~11% | 0.58 | 0.30 |

## Train & evaluate
```bash
# 1) baseline
python -m src.train_baseline --data data/dataset.csv

# 2) LoRA fine-tuning (a GPU such as Colab/Kaggle T4 is recommended)
python -m src.train_lora --data data/dataset.csv --epochs 4 --r 16

# 3) inspect mistakes
python -m src.error_analysis

# 4) per-script breakdown of the LoRA predictions
python scripts/analyze_predictions.py outputs/lora/test_predictions.csv

# 5) view experiments
mlflow ui          # http://localhost:5000
```

Quick smoke test on the sample file: `python -m src.train_baseline --data data/sample_hinglish.csv`

## Results
Held-out test set: 4,426 samples. Base model: `distilbert-base-multilingual-cased`.
LoRA config: rank 16, alpha 32, dropout 0.1, on the attention `q_lin` and `v_lin` layers.

| Model | Macro-F1 | Accuracy | Trainable params |
|-------|----------|----------|------------------|
| TF-IDF + LinearSVC (baseline) | 0.704 | not logged | n/a |
| DistilBERT-multilingual + LoRA (r=16) | 0.706 | 0.711 | 887,042 of 136,213,252 (0.65%) |

The 0.003 macro-F1 difference is within noise, so the two models should be treated as **equal**.

LoRA per-class results:

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Non-toxic (0) | 0.709 | 0.780 | 0.743 | 2,370 |
| Toxic (1) | 0.713 | 0.631 | 0.670 | 2,056 |

Confusion matrix (rows = true, columns = predicted): `[[1848, 522], [758, 1298]]`.
The model misses about 37% of toxic texts (758 false negatives).

## Serve (ONNX Runtime)
The API runs an int8-quantized ONNX model, without torch or transformers at runtime.
```bash
pip install torch -r requirements-export.txt -r requirements-serve.txt
python scripts/export_onnx.py            # needs outputs/lora/adapter
uvicorn src.api:app --port 8000
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
     -d '{"texts": ["tu bahut accha hai", "chup kar bewakoof"]}'
```

## Deploy on Render
1. Commit the trained adapter folder `outputs/lora/adapter/`.
2. In Render: **New > Blueprint**, select this repository, then apply `render.yaml`.

The Docker build merges the LoRA adapter, exports it to ONNX and quantizes it. The results table above was
measured with the PyTorch model, not the quantized one.

## Structure
```
src/
  data.py            # loading, cleaning, splitting
  train_baseline.py  # TF-IDF + SVM
  train_lora.py      # LoRA fine-tuning + MLflow
  predict.py         # inference wrapper
  api.py             # FastAPI service
  predict_onnx.py    # ONNX Runtime inference
  text.py            # text cleaning
  error_analysis.py
scripts/
  analyze_predictions.py   # per-script (Devanagari / Roman / English) breakdown
  export_onnx.py           # LoRA merge + ONNX export + int8 quantization
tests/
```

## Limitations
- **Roman Hinglish is the weakest part.** It is only about 11% of the test data and the model finds just
  about 30% of its toxic texts. The overall score is carried mostly by English text, so this is not a
  Hinglish-specific benchmark.
- **Label noise.** Some benign texts are labelled toxic (for example "he is so wonderful i love my grandkids"),
  which suggests labels from different sources were merged. This limits the achievable score.
- **No clear gain over the baseline** (see Results).
- Script groups come from a heuristic, not from human annotation.
- Toxicity labels are subjective and datasets carry annotator bias; the model can over-flag dialect or reclaimed slang.
- Not for fully automated moderation, so keep a human in the loop.

## Future work
- Train and evaluate on the Roman Hinglish subset separately
- Transliterate Devanagari text to Roman script
- Class weights or threshold tuning to improve toxic recall
- Compare with a larger model such as `xlm-roberta-base` on the same split
- Multi-label toxicity and distillation