# IndicSupport AI

> **Multilingual (Hindi / Marathi / Hinglish) Support Ticket Intent & Urgency Classifier**  
> End-to-end MLOps pipeline benchmarking a Scikit-Learn TF-IDF baseline against a fine-tuned Indic Encoder (`IndicBERT` / `XLM-RoBERTa` + ONNX) and QLoRA Small LLM (`Llama 3.2` / `Phi-3`), tracked in MLflow and served via FastAPI + Docker.

---

## Problem Statement
Indian customer support queues receive tickets in **Hindi (Devanagari)**, **Marathi (Devanagari)**, and **code-mixed Hinglish** (e.g., *"Mera ₹499 UPI se kat gaya par order confirm nahi hua"*). Standard English-only classifiers fail on mixed scripts, regional slang, and urgency cues.

**IndicSupport AI** predicts two structured outputs per ticket:
* **Intent:** `billing` | `technical` | `complaint` | `general`
* **Urgency:** `low` | `medium` | `high`

---

## Architecture

```mermaid
flowchart LR
    D["2,400 Labeled Tickets (HI / MR / Hinglish)"] --> B["Phase 1: TF-IDF + LogReg / LinearSVC"]
    D --> E["Phase 2A: IndicBERT / XLM-R Encoder"]
    D --> F["Phase 2B: QLoRA Small LLM (Llama 3.2 / Phi-3)"]
    B --> M["MLflow Experiment Tracking & Eval Table"]
    E --> M
    F --> M
    E --> O["Phase 3: ONNX Export & Latency Benchmark"]
    O --> A["FastAPI (POST /classify) + Docker"]
```

---

## Benchmark Results (Phase 1 — Baseline Complete)

All Phase 1 experiments are tracked in MLflow (`indicsupport-phase1-baseline`) using a `FeatureUnion` of word n-grams `(1, 2)` and character n-grams `char_wb (3, 5)` on a stratified `70/15/15` split (`1,679` train / `360` val / `361` test):

| Model | Test Intent Acc | Test Intent Macro-F1 | Test Urgency Acc | Test Urgency Macro-F1 | CPU P50 Latency | CPU P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tfidf_logreg` | `1.0000` | `1.0000` | `0.9695` | `0.9697` | `4.17 ms` | `7.15 ms` |
| `tfidf_linearsvc` | `1.0000` | `1.0000` | `0.9723` | `0.9728` | `5.30 ms` | `6.91 ms` |
| Indic Encoder (`IndicBERT` / `XLM-R`) | *Phase 2* | *Phase 2* | *Phase 2* | *Phase 2* | *TBD* | *TBD* |
| Zero-Shot & QLoRA LLM | *Phase 2* | *Phase 2* | *Phase 2* | *Phase 2* | *TBD* | *TBD* |

> **Engineering Note:** Phase 1 uses `2,400` structured template-generated tickets, which is why TF-IDF reaches `1.0000` on intent. In Phase 2, we introduce noisy/paraphrased Hinglish & public Bitext-seeded test cases to benchmark real semantic generalization. See [docs/DATASET_METHODOLOGY.md](docs/DATASET_METHODOLOGY.md).

---

## Quickstart

```bash
# 1. Install dependencies & editable package
pip install -r requirements.txt
pip install -e . --no-deps

# 2. Generate & split the 2,400-ticket multilingual dataset
python scripts/build_dataset.py

# 3. Train TF-IDF baselines & log runs to MLflow
python scripts/train_baseline.py

# 4. Launch MLflow UI to inspect runs & metrics
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db

# 5. Run unit & integration tests
pytest -v
```

---

## Project Structure

```text
IndicSupport_AI/
├── configs/
│   └── phase1.yaml                  # Dataset, TF-IDF, classifier, and MLflow config
├── docs/
│   └── DATASET_METHODOLOGY.md       # Hybrid data strategy, schema, and snapshot stats
├── data/
│   └── processed/                   # Generated train/val/test CSVs (gitignored)
├── src/indicsupport/
│   ├── config.py                    # Typed config loader & label constants
│   ├── data/generator.py            # HI/MR/Hinglish ticket generator + stratified splitter
│   └── models/baseline.py           # Word + char_wb TF-IDF + LogReg/LinearSVC + MLflow
├── scripts/
│   ├── build_dataset.py             # CLI to generate & split dataset
│   └── train_baseline.py            # CLI to train baselines & log to MLflow
├── tests/
│   ├── test_dataset.py              # Schema, uniqueness, and split-leakage tests
│   └── test_baseline.py             # End-to-end training & single-ticket inference tests
├── pyproject.toml
└── requirements.txt
```

---

## Tech Stack
* **Language:** Python 3.11+
* **Deep Learning & Fine-Tuning:** PyTorch, Hugging Face (`transformers`, `peft`, `bitsandbytes`, `datasets`), Indic Encoders (`IndicBERT` / `XLM-RoBERTa`) & Small LLMs (`Llama 3.2 1B/3B` / `Phi-3`)
* **Baseline & Metrics:** Scikit-Learn (TF-IDF + Logistic Regression / SVM), Accuracy, Macro-F1, Per-Class F1
* **Experiment Tracking:** MLflow
* **Optimization & Serving:** ONNX Runtime, FastAPI, Pydantic v2, Docker

---

## API Contract (`POST /classify`)
* **Input:** `{"text": "Mera payment kat gaya par order confirm nahi hua"}`
* **Output:** `{"intent": "billing", "urgency": "high", "confidence": 0.94, "latency_ms": 28.4}`

---

## Documentation
* [Dataset Methodology & Architecture Rationale](docs/DATASET_METHODOLOGY.md) — Public seed sources, hybrid HI/MR/Hinglish strategy, leakage rules, and Encoder vs. LLM trade-offs.
* [Build Plan](BUILD_PLAN.md) — Phased execution roadmap.

---

## Deliverable Checklist
- [x] `1,500–3,000` labeled tickets (`2,400` Hindi / Marathi / Hinglish tickets with stratified `70/15/15` split)
- [x] `scikit-learn` TF-IDF baseline built and scored (`tfidf_logreg` & `tfidf_linearsvc`)
- [x] Phase 1 runs tracked in MLflow (`sqlite:///mlruns/mlflow.db`)
- [ ] LoRA / QLoRA & Indic Encoder fine-tuning completed (`IndicBERT` / `Llama 3.2`)
- [ ] Before/after comparison table (Baseline vs. Indic Encoder vs. Zero-Shot LLM vs. Fine-Tuned)
- [ ] ONNX-exported model + latency benchmark
- [ ] FastAPI `POST /classify` endpoint + Pytest suite
- [ ] `Dockerfile` + `docker-compose.yml` + live deployment
- [ ] Final demo video & architecture polish
