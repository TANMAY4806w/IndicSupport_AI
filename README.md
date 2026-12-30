# IndicSupport AI

[![CI](https://github.com/TANMAY4806w/IndicSupport_AI/actions/workflows/ci.yml/badge.svg)](https://github.com/TANMAY4806w/IndicSupport_AI/actions/workflows/ci.yml)

> **Multilingual (Hindi / Marathi / Hinglish) Support Ticket Intent & Urgency Classifier**  
> End-to-end MLOps pipeline benchmarking a Scikit-Learn TF-IDF baseline against a fine-tuned Multilingual Encoder (`distilbert-base-multilingual-cased` + ONNX INT8) and LoRA Small LLM (`Qwen2.5-0.5B-Instruct`), tracked in MLflow and served via FastAPI + Docker.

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
    D["2,400 Hybrid Tickets (HI / MR / Hinglish)"] --> B["Phase 1: TF-IDF + LogReg / LinearSVC"]
    D --> E["Phase 2A: DistilBERT Dual-Head Encoder"]
    D --> F["Phase 2B: Qwen2.5-0.5B LoRA SFT"]
    B --> M["MLflow Experiment Tracking & Eval Table"]
    E --> M
    F --> M
    E --> O["Phase 3: ONNX FP32/INT8 & CPU Benchmark"]
    O --> A["FastAPI (POST /classify) + Docker"]
```

---

## Benchmark Results (Phase 1, 2 & 3 Complete)

All experiments are tracked in MLflow (`indicsupport-phase1-baseline`, `indicsupport-phase2-transformers`, `indicsupport-phase3-onnx`) on the stratified `2,400`-ticket hybrid dataset (`1,679` train / `360` val / `361` test):

| Model | Test Intent Acc | Test Intent Macro-F1 | Test Urgency Acc | Test Urgency Macro-F1 | P50 Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tfidf_logreg` (CPU) | `1.0000` | `1.0000` | `0.9668` | `0.9674` | `2.33 ms` | `3.99 ms` |
| `tfidf_linearsvc` (CPU) | `1.0000` | `1.0000` | `0.9640` | `0.9641` | `4.91 ms` | `7.39 ms` |
| `distilbert-mbert` Dual-Head (GPU) | `0.9778` | `0.9779` | **`0.9778`** | **`0.9777`** | `7.46 ms` | `15.91 ms` |
| `Qwen2.5-0.5B` Zero-Shot (GPU, 120-slice) | `0.1750` | `0.0745` | `0.3583` | `0.1759` | `676.23 ms` | `898.87 ms` |
| `Qwen2.5-0.5B` LoRA SFT (GPU, 120-slice) | `0.9250` | `0.9212` | `0.9417` | `0.9414` | `1,167.80 ms` | `1,447.00 ms` |

### Phase 3: ONNX Optimization & Quantization (CPU Benchmark)

Exported `distilbert-mbert` to ONNX and applied INT8 dynamic quantization (`scripts/export_onnx.py`):

| Runtime | Model Size (MB) | Intent Macro-F1 | Urgency Macro-F1 | CPU P50 Latency | CPU P95 Latency | Speedup vs PyTorch CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pytorch_cpu` | `514.0` | `0.9779` | `0.9777` | `39.53 ms` | `83.24 ms` | `1.0×` |
| `onnx_fp32_cpu` | `514.1` | `0.9779` | `0.9777` | `14.25 ms` | `21.77 ms` | `2.8×` |
| **`onnx_int8_cpu`** | **`128.9`** | `0.9696` | `0.9660` | **`6.05 ms`** | **`10.89 ms`** | **`6.5×`** |

> **Key Engineering Takeaways:**
> 1. **LoRA Fine-Tuning Works:** Fine-tuning only `0.22%` (`1.08M`) of `Qwen2.5-0.5B` parameters boosted Intent Macro-F1 from **`0.0745` → `0.9212`** and Urgency Macro-F1 from **`0.1759` → `0.9414`** with `100%` valid JSON output.
> 2. **ONNX INT8 Production Speed:** Quantizing `distilbert-mbert` to INT8 shrank the model **4×** (`514 MB` → `128.9 MB`) and cut CPU P50 latency **6.5×** (`39.53 ms` → **`6.05 ms`**) with `<1%` F1 trade-off—eliminating the need for a GPU in production serving.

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

# 5. Export to ONNX FP32 & INT8 + CPU benchmark
python scripts/export_onnx.py

# 6. Start FastAPI inference server
uvicorn indicsupport.api.app:app --host 0.0.0.0 --port 8000

# 7. Run unit & API integration tests
pytest -v
```

---

## Project Structure

```text
IndicSupport_AI/
├── .github/workflows/ci.yml         # GitHub Actions CI (pytest on push/PR)
├── configs/
│   ├── phase1.yaml                  # Dataset, TF-IDF, classifier, and MLflow config
│   └── phase2.yaml                  # Encoder & LoRA LLM training hyperparameters
├── docs/
│   ├── DATASET_METHODOLOGY.md       # Hybrid data strategy, schema, and snapshot stats
│   ├── demo/IndicSupport_AI_Demo.mp4# AI-voiced Swagger UI demo walkthrough
│   └── images/                      # FastAPI Swagger UI screenshots
├── data/
│   ├── raw/                         # Cached Bitext public seed (gitignored)
│   └── processed/                   # Generated train/val/test CSVs (gitignored)
├── src/indicsupport/
│   ├── config.py                    # Typed config loaders & label constants
│   ├── data/
│   │   ├── generator.py             # HI/MR/Hinglish hybrid generator + stratified splitter
│   │   └── public_seed.py           # Bitext Hugging Face seed loader & Hinglish adapter
│   ├── models/
│   │   ├── baseline.py              # Word + char_wb TF-IDF + LogReg/LinearSVC + MLflow
│   │   ├── encoder.py               # DualHeadEncoder (DistilBERT) + FP16 training
│   │   ├── llm.py                   # Qwen2.5-0.5B Zero-Shot & LoRA SFT + MLflow
│   │   └── onnx_export.py           # ONNX FP32/INT8 export & CPU latency benchmark
│   └── api/
│       ├── app.py                   # FastAPI service (POST /classify, GET /health)
│       └── schemas.py               # Pydantic v2 request/response schemas
├── scripts/
│   ├── build_dataset.py             # CLI to generate & split hybrid dataset
│   ├── train_baseline.py            # CLI to train Phase 1 TF-IDF baselines
│   ├── train_encoder.py             # CLI to fine-tune Phase 2 DualHeadEncoder
│   ├── train_llm.py                 # CLI to benchmark Zero-Shot & LoRA LLM
│   ├── generate_phase2_report.py    # CLI to build unified Phase 1 vs Phase 2 table
│   └── export_onnx.py               # CLI to export ONNX FP32/INT8 & benchmark CPU
├── tests/
│   ├── test_dataset.py              # Schema, uniqueness, and split-leakage tests
│   ├── test_baseline.py             # End-to-end training & single-ticket inference tests
│   └── test_api.py                  # FastAPI /health, /classify, and validation tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── requirements.txt
```

---

## Tech Stack
* **Language:** Python 3.11+
* **Deep Learning & Fine-Tuning:** PyTorch, Hugging Face (`transformers`, `peft`, `accelerate`, `datasets`), `distilbert-base-multilingual-cased` & `Qwen2.5-0.5B-Instruct`
* **Baseline & Metrics:** Scikit-Learn (TF-IDF + Logistic Regression / LinearSVC), Accuracy, Macro-F1, Per-Class F1
* **Experiment Tracking:** MLflow
* **Optimization & Serving:** ONNX, ONNX Runtime (INT8 Dynamic Quantization), FastAPI, Pydantic v2, Docker, GitHub Actions

---

## API Contract (`POST /classify`)
* **Input:** `{"text": "Mera ₹499 UPI se kat gaya par order confirm nahi hua, urgent!"}`
* **Output:**
```json
{
  "intent": "billing",
  "urgency": "high",
  "confidence": 0.974,
  "intent_confidence": 0.9923,
  "urgency_confidence": 0.974,
  "route_decision": "auto_route",
  "model_backend": "onnx_int8",
  "latency_ms": 6.05
}
```

---

## Live API Demo (FastAPI Swagger UI)

* **Video Walkthrough (Hinglish, Hindi & Marathi Live Classification):** [Watch Demo Video (`docs/demo/IndicSupport_AI_Demo.mp4`)](docs/demo/IndicSupport_AI_Demo.mp4)

![IndicSupport AI Swagger UI](docs/images/swagger_overview.png)
![Live Hinglish Classification Response](docs/images/swagger_classify_hinglish.png)

---

## Documentation
* [Dataset Methodology & Architecture Rationale](docs/DATASET_METHODOLOGY.md) — Public seed sources, hybrid HI/MR/Hinglish strategy, leakage rules, and Encoder vs. LLM trade-offs.
* [Build Plan](BUILD_PLAN.md) — Phased execution roadmap.

---

## Deliverable Checklist
- [x] `1,500–3,000` labeled tickets (`2,400` Hindi / Marathi / Hinglish tickets with stratified `70/15/15` split)
- [x] `scikit-learn` TF-IDF baseline built and scored (`tfidf_logreg` & `tfidf_linearsvc`)
- [x] Phase 1 runs tracked in MLflow (`sqlite:///mlruns/mlflow.db`)
- [x] Phase 2 fine-tuning completed (`distilbert-mbert` Dual-Head Encoder + `Qwen2.5-0.5B` LoRA SFT)
- [x] Before/after comparison table (Baseline vs. Multilingual Encoder vs. Zero-Shot LLM vs. LoRA LLM)
- [x] ONNX-exported model + latency benchmark (`onnx_fp32` & `onnx_int8` — `6.05 ms` CPU P50)
- [x] FastAPI `POST /classify` & `GET /health` endpoints + Pytest suite
- [x] `Dockerfile` + `docker-compose.yml` ready for deployment
- [x] Final demo video & architecture polish (`docs/demo/IndicSupport_AI_Demo.mp4`)
