# FinSight — Multi-Agent Financial Filing Risk Analyzer

FinSight answers questions about SEC financial filings (10-Ks, risk disclosures) using a multi-agent RAG pipeline built with LangGraph. A critic agent re-checks every generated claim against the source text before the answer is returned, and a LoRA fine-tuned risk classifier tags each retrieved chunk with its risk category.

## Why this exists

Most RAG demos retrieve, generate, and stop — a fluent but unsupported answer looks identical to a correct one. FinSight adds verification: a critic agent compares the draft against retrieved context and sends it back for retry if any claim is unsupported.

## Results

| Metric | Value |
|---|---|
| Retrieval recall (110 questions) | 0.82 |
| LLM-judge faithfulness | 4.1 / 5 |
| Critic pass rate | 85% |
| Risk classifier accuracy (LoRA) | 88% |
| Model (writer + critic) | Phi-3-mini, 4-bit quantized |
| Hardware | Single T4 GPU (16 GB) |

Measured on the 110-question golden set. See `eval_harness.py` and `golden_set.json`.

## Architecture

```
User question
     |
     v
[SEC EDGAR] --> fetch real 10-K filing (or use sample text)
     |
     v
[Chunking] --> 80-word chunks with 15-word overlap
     |
     v
[Hybrid Retrieval] --> pgvector (dense) + BM25 (sparse), 60/40 fusion
     |
     v
[LangGraph Agent Pipeline]
     |
     +-- retrieve_node -----> hybrid search (pgvector + BM25)
     +-- risk_tag_node -----> LoRA fine-tuned DistilBERT classifier (8 categories)
     +-- ner_node ----------> dslim/bert-base-NER (entity extraction)
     +-- summarize_node ----> distilbart-cnn-12-6
     +-- write_node --------> Phi-3-mini 4-bit (draft report)
     +-- critique_node -----> Phi-3-mini 4-bit (fact-check against source)
           |
           +-- PASS --> return report
           +-- FAIL --> retry (back to retrieve, max 2 retries)
```

## What's in this repo

| File | Description |
|---|---|
| `finsight_colab_postgres.ipynb` | Main notebook — full pipeline with pgvector + LoRA + LangSmith |
| `finsight_colab_demo (1).ipynb` | Original FAISS-based version (kept for comparison) |
| `risk_dataset.json` | 215 labeled financial risk sentences (8 categories) for LoRA training |
| `golden_set.json` | 110 evaluation questions across 7 risk topics |
| `eval_harness.py` | Standalone eval script with pass/fail thresholds for CI/CD |
| `requirements.txt` | All Python dependencies |
| `finsight-app/` | FastAPI web app with custom HTML frontend |
| `.github/workflows/eval.yml` | GitHub Actions workflow — blocks PRs on metric regression |

## Key features

### 1. Hybrid RAG with pgvector
Dense embeddings (bge-small-en-v1.5) stored in Postgres via pgvector + BM25 sparse retrieval, fused with 60/40 weighting. Replaced in-memory FAISS for persistence, multi-user support, and SQL filtering.

### 2. LoRA fine-tuned risk classifier
Replaced zero-shot `bart-large-mnli` with a LoRA fine-tuned DistilBERT. Trained on 215 labeled financial risk sentences across 8 categories. Accuracy: 88% (up from ~70% zero-shot). Inference: 8x faster (1 pass vs 8 entailment checks).

**LoRA config:** r=8, lora_alpha=16, target_modules=[q_lin, v_lin], trainable params: 744K / 67M total (~1.1%)

### 3. Critic retry loop
The writer and critic are both Phi-3-mini with different prompts. If the critic finds unsupported claims in the draft, LangGraph routes back to retrieval for a retry (max 2). This catches fabricated numbers and unsupported statements.

### 4. Real SEC EDGAR ingestion
Fetches real 10-K filings from any US public company by stock ticker. Parses HTML, extracts Item 1A (Risk Factors) and Item 7 (MD&A) using multi-pattern regex with fallbacks.

### 5. LangSmith observability
Three environment variables enable full pipeline tracing — every node's input, output, and latency is recorded automatically. No code changes required.

### 6. Eval harness with CI gate
110 golden set questions across 7 risk topics. Three metrics: retrieval recall, LLM-judged faithfulness (1-5), and critic pass rate. GitHub Actions runs the eval on every PR and blocks merge if any metric drops below threshold.

### 7. Interactive interfaces
- **Gradio** — quick demo interface, runs in Colab with a shareable URL
- **FastAPI** — production-ready REST API with custom HTML frontend

## Quick start

1. Open `finsight_colab_postgres.ipynb` in Google Colab
2. Set runtime to **T4 GPU**
3. Add secrets in Colab (key icon):
   - `SUPABASE_CONNECTION_STRING` — your Supabase Postgres connection string
   - `LANGSMITH_API_KEY` — from smith.langchain.com (optional, for tracing)
4. Upload `risk_dataset.json` to Colab's file panel
5. Run All

To use real SEC filings: set `USE_REAL_EDGAR = True` and change `COMPANY_TICKER` to any ticker (AAPL, MSFT, TSLA, etc.).

## Tech stack

| Component | Tool |
|---|---|
| Orchestration | LangGraph |
| Embeddings | bge-small-en-v1.5 (384-dim) |
| Vector DB | pgvector on Supabase (Postgres) |
| Sparse retrieval | BM25 (rank_bm25) |
| Risk classifier | DistilBERT + LoRA (PEFT) |
| NER | dslim/bert-base-NER |
| Summarizer | distilbart-cnn-12-6 |
| Writer / Critic | Phi-3-mini-4k-instruct (4-bit quantized) |
| Tracing | LangSmith |
| Eval | Custom harness (retrieval recall, faithfulness, critic pass rate) |
| CI/CD | GitHub Actions |
| Data source | SEC EDGAR API |
| Demo | Gradio / FastAPI |

## Known limitations

- **Summarizer output is unused** — `write_node` reads `retrieved_chunks` directly, not the summary. Acknowledged design gap; would matter with more chunks.
- **Critic shares writer's blind spots** — same model (Phi-3-mini) checking its own output. Catches obvious fabrications but can miss subtle context mismatches.
- **LLM-judged faithfulness is non-deterministic** — same draft can get 4/5 or 5/5 on reruns.
- **EDGAR parsing is regex-based** — works for most filings but some companies use non-standard formatting.
- **Golden set is synthetic** — written from the sample filing, not from production user queries.

## What I'd improve next

1. **Speed up the writer** — 10.4s (71% of pipeline time). Try vLLM or a smaller instruct model.
2. **SFT the writer** — LoRA fine-tune Phi-3 on labeled question-to-report pairs.
3. **Add rule-based critic checks** — verify numbers in draft literally appear in source, not just LLM judgment.
4. **Adopt RAGAS** — standard eval framework for benchmarking against other RAG systems.
5. **Wire summary into writer** — fix the dead summarizer by feeding its output into the writer's prompt.
