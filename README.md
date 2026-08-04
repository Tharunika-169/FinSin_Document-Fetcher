# FinSight — Multi-Agent Financial Filing Risk Analyzer

FinSight answers questions about financial filings (10-Ks, risk disclosures) using a multi-agent RAG pipeline built in LangGraph, with a critic agent that re-checks every generated claim against the source text before the answer is returned. The goal isn't just retrieve-and-generate — it's to catch and correct unsupported claims before they reach the user.

## Why this exists

Most RAG demos retrieve, generate, and stop, so a fluent but unsupported answer looks identical to a correct one. FinSight adds a verification step: a critic agent decomposes the draft answer into individual claims and checks each one against the retrieved context. If a claim isn't supported, the writer agent revises before anything is returned.

## Results

| Metric | Value |
|---|---|
| Retrieval recall | 0.89 |
| LLM-judge faithfulness | 5/5 |
| Model (writer + critic) | Phi-3-mini, 4-bit quantized |
| Hardware | Single T4 GPU (16 GB) |

(Measured on an initial evaluation set — see eval.yml / golden_set.json for the harness and question set. Numbers will move as the eval set grows; see Limitations below.)

## Architecture

```
                question
                    |
                    v
              [ Retrieve ]   hybrid: FAISS (dense) + BM25 (sparse)
                    |
                    v
               [ Writer ]    drafts an answer from retrieved chunks
                    |
                    v
               [ Critic ]    checks each claim against source text
                    |
        supported? -+- yes --> return answer
                    |
                    +- no ---> back to Writer with the failed claims
```

• **Hybrid retrieval (FAISS + BM25):** dense retrieval alone misses exact matches on section numbers, tickers, and defined terms that are common in filings; sparse retrieval alone misses paraphrased questions. Combining both covers more of the corpus than either alone.

• **Critic-driven retry loop:** the critic doesn't just score the answer, it identifies which claims failed, and the writer gets a second attempt with that feedback. This is what LangGraph's graph structure is used for: retrieve to write to critique to (retry or return).

• **4-bit Phi-3-mini for both roles:** kept the whole pipeline inside a single free-tier T4 GPU, no paid inference API required to run it.

## Repo contents

• `finsight_colab_demo.ipynb` — end-to-end pipeline: ingest to chunk to hybrid retrieve to write to critique

• `finsight_colab_postgres.ipynb` — Postgres-backed variant for persisting the vector index

• `golden_set.json` — evaluation question set with expected supporting passages

• `risk_dataset.json` — source filing data used for retrieval

• `.github/workflows/eval.yml` — CI job that reruns the eval set on push

## Run it

```
git clone https://github.com/Tharunika-169/FinSin_Document-Fetcher.git
cd FinSin_Document-Fetcher
pip install -r requirements.txt
```

Open `finsight_colab_demo.ipynb` and run all cells. It loads `risk_dataset.json`, builds the hybrid index, and lets you ask questions interactively.

## Limitations

• Evaluated on an initial question set (`golden_set.json`); recall and faithfulness numbers will move as the eval set grows.

• The critic and writer share one model — a stronger, separate critic model would likely catch more subtle unsupported claims.

• Currently single-document / single-session; no persistence of retrieval index across runs outside the Postgres variant.

## Roadmap

• Expand the golden eval set and report faithfulness with confidence intervals

• Swap in a dedicated reranker after fusion

• Add a lightweight API (FastAPI) and a small demo UI
