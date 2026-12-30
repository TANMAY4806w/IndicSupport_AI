# Dataset Methodology & Architecture Rationale

## 1. The Data Problem in Indic Support Routing
Building a production classifier for Indian customer support queues requires labeled tickets across **three language modes**:
- **Hindi (Devanagari)** (`hi`)
- **Marathi (Devanagari)** (`mr`)
- **Hinglish (Romanized code-mixed)** (`hinglish`)

Each ticket must carry **two structured labels**:
- `intent`: `billing`, `technical`, `complaint`, `general`
- `urgency`: `low`, `medium`, `high`

### Why Public Datasets Alone Are Not Enough
1. **Enterprise Privacy:** Production support logs contain PII (order IDs, phone numbers, UPI IDs, addresses), so companies do not publish raw ticket dumps.
2. **Schema & Language Gap:** Open benchmarks such as Bitext Customer Support are English-only, while open Indic NLP datasets (e.g., L3Cube Marathi collections, IndicCorp, or standalone Kaggle Hinglish sets) do not provide unified `intent` + `urgency` annotations across Hindi, Marathi, and Hinglish in one schema.

### Why Purely Template-Synthetic Data Is Not Enough
In our initial Phase 1 run (`2,400` template-generated tickets), the `scikit-learn` TF-IDF baseline achieved **`1.0000` intent accuracy**. While useful for validating the end-to-end pipeline and MLflow tracking, `1.00` accuracy indicates **surface-pattern memorization** rather than real semantic generalization. Real Indian support tickets include:
- Phonetic spelling variations and typos (*"pese kt gye"*, *"plz jaldi kro"*)
- Mixed intents (*"App crash hua aur mera ₹499 bhi kat gaya"*)
- Informal WhatsApp/chat phrasing without standard punctuation

---

## 2. Our Industry-Aligned Hybrid Dataset Strategy

To balance realism, label consistency, and zero PII exposure, we follow a **3-layer Hybrid Dataset Pipeline**:

```text
[1. Public Seed Corpus]          (Bitext Customer Support / Open Indic Corpora)
          │
          ▼
[2. Indic Localization & Noise]  (Adapt/translate into HI, MR, Hinglish + typos/slang)
          │
          ▼
[3. Controlled Synthetic Fill]   (Balance rare intent × urgency × language slices)
          │
          ▼
[Stratified 70/15/15 Split]      (Zero text overlap; unseen phrasing in test.csv)
```

### Base Public Sources Referenced
- **Primary Intent & Phrasing Seed:** [`bitext/Bitext-customer-support-llm-chatbot-training-dataset`](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) (Hugging Face) — provides real-world customer support intent structures (billing, refunds, account/technical issues, complaints, general inquiries) mapped to our 4-class `intent` taxonomy.
- **Indic & Code-Mixed Context:** Open Hinglish conversational patterns and Marathi NLP resources (e.g., L3Cube Marathi) to ground regional phrasing and Devanagari/Romanized code-mixing.

### Dataset Schema
Every row in `data/processed/{tickets_full,train,val,test}.csv` follows this contract:

| Column | Type | Description |
| :--- | :--- | :--- |
| `ticket_id` | `string` | Unique ticket identifier (`TKT-00001`) |
| `text` | `string` | Raw customer support message (HI / MR / Hinglish) |
| `language` | `string` | `hi`, `mr`, or `hinglish` |
| `intent` | `string` | `billing`, `technical`, `complaint`, or `general` |
| `urgency` | `string` | `low`, `medium`, or `high` |
| `source` | `string` | Provenance tag (`public_seed_adapted`, `synthetic_multilingual_v1`, etc.) |
| `char_len` | `int` | Character length of `text` |

### Split & Leakage Rules
- **Stratified `70 / 15 / 15` split** on `(intent, urgency, language)`.
- **Zero exact-text overlap** across `train.csv`, `val.csv`, and `test.csv`.
- **Hard test evaluation:** `test.csv` preserves noisy/paraphrased variants so `TF-IDF` vs. `IndicBERT / XLM-RoBERTa` vs. `QLoRA LLM` comparisons reflect real generalization.

---

## 3. Current Dataset Snapshot (`v2` Hybrid — `2,400` Tickets)

* **Total rows:** `2,400` unique tickets (`1,800` `synthetic_multilingual_v1` + `600` `bitext_hinglish_adapted`)
* **Splits:** `train.csv`: `1,679`, `val.csv`: `360`, `test.csv`: `361`
* **Character length (`char_len`):** min `23`, 25th percentile `73`, median `85`, mean `85.6`, 75th percentile `98`, max `152`
* **Urgency distribution:** `medium` (`953`), `high` (`859`), `low` (`588`)

### Intent × Language Breakdown

| Intent | Hindi (`hi`) | Hinglish (`hinglish`) | Marathi (`mr`) | Total |
| :--- | :---: | :---: | :---: | :---: |
| `billing` | 146 | 337 | 117 | **600** |
| `complaint` | 160 | 337 | 103 | **600** |
| `general` | 157 | 339 | 104 | **600** |
| `technical` | 166 | 325 | 109 | **600** |
| **Total** | **629** | **1,338** | **433** | **2,400** |

### Representative Sample Tickets

| Language | Intent | Urgency | Sample Text |
| :--- | :--- | :--- | :--- |
| `hi` | `technical` | `medium` | नोटिफिकेशन बंद हो गए हैं और ऑर्डर स्टेटस अपडेट नहीं हो रहा — जल्दी मदद करें। |
| `hi` | `complaint` | `medium` | एक समस्या है: आपकी सर्विस बहुत धीमी है, हर बार #TXN-7712 जैसे ऑर्डर समय पर नहीं आते जल्दी मदद करें। |
| `hinglish` | `complaint` | `medium` | Hi team, Repeatedly ticket raise kar raha hu subah se par sirf automated reply milta hai update de dijiye. |
| `hinglish` | `general` | `low` | Order #ORD-4821 ka delivery status aur expected date check karna tha — bas jaankari chahiye thi. |
| `mr` | `general` | `medium` | एक अडचण आहे: ऑर्डर #ORD-4821 ची डिलिव्हरी स्थिती आणि अंदाजे तारीख तपासायची होती. |
| `mr` | `general` | `low` | नमस्कार, mobile app मधून जीएसटी इनव्हॉइस पीडीएफ कशी डाउनलोड करावी. |

---

## 4. Why We Benchmark Both Encoders & LLMs in Phase 2
Industry helpdesks (e.g., Flipkart, Swiggy, Freshworks) rarely deploy a generative decoder LLM alone for fixed-class routing due to autoregressive latency (`50–200+ ms`) and GPU cost. Instead, production systems use:
1. **Multilingual Encoders (`IndicBERT` / `XLM-RoBERTa`) + ONNX INT8:** `10–30 ms` CPU inference, 3–5× cheaper per million requests.
2. **Small Fine-Tuned LLMs (`Llama 3.2 1B` / `Qwen2.5` via QLoRA):** Strong zero/few-shot reasoning on ambiguous or multi-intent tickets, used as a **cascade fallback** when encoder confidence is `< 0.80`.

Benchmarking **TF-IDF Baseline** vs. **Fine-Tuned Indic Encoder (ONNX)** vs. **Zero-Shot & QLoRA LLM** in MLflow gives us a complete accuracy–latency–cost trade-off table.
