# IndicSupport AI — Build Plan

## Phase 1: Dataset & Baseline
1. Build `data/` pipeline combining public Indic datasets + synthetic Hindi/Marathi/Hinglish support tickets (`1,500–3,000` rows) labeled with:
   * `intent`: `billing`, `technical`, `complaint`, `general`
   * `urgency`: `low`, `medium`, `high`
2. Stratified train/val/test split (`70/15/15`).
3. Train `scikit-learn` TF-IDF + Logistic Regression / LinearSVC baseline and log metrics to MLflow.

## Phase 2: LoRA / QLoRA Fine-Tuning & Evaluation
1. Benchmark zero-shot base model (`Llama 3.2 1B/3B` or `Phi-3-mini`) on test split.
2. Run QLoRA fine-tuning (`peft` + `trl` / `transformers`) logging hyperparameters, loss curves, and per-class F1 to MLflow.
3. Generate comparison table: **TF-IDF Baseline vs Zero-Shot Base LLM vs QLoRA Fine-Tuned**.

## Phase 3: ONNX Optimization & FastAPI Serving
1. Export/quantize model to **ONNX** and benchmark P50/P95 CPU/GPU latency before vs after.
2. Build FastAPI service (`POST /classify`, `GET /health`) with Pydantic v2 validation and request logging.
3. Write `pytest` tests + `Dockerfile` + `docker-compose.yml` and deploy.
