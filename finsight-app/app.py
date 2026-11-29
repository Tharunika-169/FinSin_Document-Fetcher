"""
FinSight FastAPI App — Production-ready API for financial filing analysis.

Run in Colab:
    !pip install fastapi uvicorn pyngrok
    Then run the last cell to start the server with a public URL.

Run locally:
    uvicorn app:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import time

# ═══ FastAPI App ═══
app = FastAPI(
    title="FinSight API",
    description="Multi-agent RAG over SEC financial filings",
    version="1.0.0",
)

# Serve the frontend
app.mount("/static", StaticFiles(directory="static"), name="static")


# ═══ Request/Response Models ═══
class AnalyzeRequest(BaseModel):
    ticker: str = "AAPL"
    question: str = "What are the main risk factors?"


class AnalyzeResponse(BaseModel):
    ticker: str
    question: str
    report: str
    critic_verdict: str
    risk_tags: list
    entities: list
    retries: int
    latency_seconds: float
    chunks_retrieved: int
    filing_chars: int


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool


# ═══ Global state — models loaded once at startup ═══
pipeline_ready = False
pipeline_components = {}


def load_pipeline():
    """Load all models and set up the pipeline. Called once at startup."""
    global pipeline_ready, pipeline_components

    import torch
    import json
    import random
    import re
    import numpy as np
    import requests
    from bs4 import BeautifulSoup
    from datasets import Dataset
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM,
        AutoModelForSeq2SeqLM, AutoConfig, BitsAndBytesConfig,
        TrainingArguments, Trainer, pipeline as hf_pipeline
    )
    from peft import LoraConfig, get_peft_model, TaskType
    from sklearn.metrics import accuracy_score
    from sentence_transformers import SentenceTransformer
    from rank_bm25 import BM25Okapi
    import psycopg2
    from pgvector.psycopg2 import register_vector
    from google.colab import userdata

    device = 0 if torch.cuda.is_available() else -1
    print("Loading pipeline components...")

    # ── Database connection ──
    conn = psycopg2.connect(userdata.get('SUPABASE_CONNECTION_STRING'))
    register_vector(conn)
    cur = conn.cursor()
    print("  Connected to Supabase")

    # ── Embedding model ──
    embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5",
                                      device="cuda" if torch.cuda.is_available() else "cpu")
    print("  Embedding model loaded")

    # ── Risk classifier (LoRA) ──
    with open("/content/risk_dataset.json") as f:
        all_data = json.load(f)

    random.seed(42)
    random.shuffle(all_data)
    split = int(0.85 * len(all_data))
    train_data, val_data = all_data[:split], all_data[split:]

    _risk_label_list = sorted(set(d["label"] for d in all_data))
    _risk_label2id = {l: i for i, l in enumerate(_risk_label_list)}
    _risk_id2label = {i: l for l, i in _risk_label2id.items()}

    _risk_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    def _make_ds(examples):
        enc = _risk_tokenizer([e["text"] for e in examples], truncation=True, padding="max_length", max_length=128)
        enc["labels"] = [_risk_label2id[e["label"]] for e in examples]
        return Dataset.from_dict(enc)

    train_ds = _make_ds(train_data)
    val_ds = _make_ds(val_data)

    _risk_base = AutoModelForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=len(_risk_label_list),
        id2label=_risk_id2label, label2id=_risk_label2id)

    _risk_base = get_peft_model(_risk_base, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
        lora_dropout=0.1, target_modules=["q_lin", "v_lin"]))

    _trainer = Trainer(
        model=_risk_base,
        args=TrainingArguments(
            output_dir="./risk-lora", num_train_epochs=15,
            per_device_train_batch_size=16, per_device_eval_batch_size=32,
            eval_strategy="epoch", save_strategy="no",
            learning_rate=5e-4, weight_decay=0.01, report_to="none",
            fp16=torch.cuda.is_available()),
        train_dataset=train_ds, eval_dataset=val_ds,
        compute_metrics=lambda ep: {"accuracy": accuracy_score(ep.label_ids, np.argmax(ep.predictions, axis=-1))})

    _trainer.train()
    _risk_model = _risk_base.merge_and_unload()
    risk_classifier = hf_pipeline("text-classification", model=_risk_model,
                                   tokenizer=_risk_tokenizer, device=device, top_k=None)
    print("  Risk classifier trained")

    # ── NER ──
    ner_pipeline = hf_pipeline("ner", model="dslim/bert-base-NER",
                                aggregation_strategy="simple", device=device)
    print("  NER loaded")

    # ── Summarizer ──
    summarizer_tokenizer = AutoTokenizer.from_pretrained("sshleifer/distilbart-cnn-12-6")
    summarizer_model = AutoModelForSeq2SeqLM.from_pretrained("sshleifer/distilbart-cnn-12-6").to(
        "cuda" if torch.cuda.is_available() else "cpu")
    print("  Summarizer loaded")

    # ── Writer/Critic (Phi-3) ──
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    llm_name = "microsoft/Phi-3-mini-4k-instruct"
    llm_config = AutoConfig.from_pretrained(llm_name, trust_remote_code=False)
    llm_tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=False)
    llm_model = AutoModelForCausalLM.from_pretrained(
        llm_name, config=llm_config, quantization_config=bnb_config,
        device_map="auto", trust_remote_code=False)
    print("  Phi-3 loaded")

    # ── Helper functions ──
    def summarize_text(text, max_length=120, min_length=20):
        inputs = summarizer_tokenizer(text, return_tensors="pt", truncation=True, max_length=1024).to(summarizer_model.device)
        output_ids = summarizer_model.generate(**inputs, max_length=max_length, min_length=min_length, do_sample=False)
        return summarizer_tokenizer.decode(output_ids[0], skip_special_tokens=True)

    def run_llm(prompt, max_new_tokens=300):
        messages = [{"role": "user", "content": prompt}]
        inputs = llm_tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                     return_tensors="pt", return_dict=True).to(llm_model.device)
        output = llm_model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     pad_token_id=llm_tokenizer.eos_token_id)
        input_len = inputs["input_ids"].shape[-1]
        return llm_tokenizer.decode(output[0][input_len:], skip_special_tokens=True).strip()

    # ── EDGAR functions ──
    SEC_USER_AGENT = "Tharunika FinSight tharunikabalakrishnan@gmail.com"

    SAMPLE_FILING_TEXT = """Item 1A. Risk Factors\n\nOur business is subject to a number of risks that could materially affect our future results. Supply chain disruptions, including delays in semiconductor components from third-party manufacturers in Taiwan and South Korea, increased our unit costs by approximately 8% during the fiscal year and may continue to affect our ability to meet product demand.\n\nWe are currently subject to litigation related to patent infringement claims filed by a competitor in the United States District Court for the District of Delaware. An unfavorable outcome could result in monetary damages or an injunction affecting our ability to sell certain products.\n\nChanges in international trade policy, including new tariffs on imported components, could increase our cost of goods sold by an estimated 3-5% if current tariff schedules remain in effect through the next fiscal year.\n\nOur revenue is concentrated among a small number of large enterprise customers. The loss of any single major customer, representing more than 10% of total revenue, could have a material adverse effect on our financial condition.\n\nWe rely on cloud infrastructure providers for the majority of our data processing needs. Any extended outage or security breach at a major provider could disrupt operations and harm customer trust.\n\nForeign currency exchange rate fluctuations, particularly in the euro and Japanese yen, affected reported revenue by approximately 2% relative to constant-currency growth during the most recent quarter.\n\nItem 7. Management's Discussion and Analysis\n\nTotal revenue increased 6% year-over-year, driven by growth in our cloud services segment, partially offset by softness in hardware sales attributable to the supply chain constraints described above. Operating margin declined 120 basis points due to elevated component costs and increased legal expenses related to the pending litigation."""

    def fetch_real_10k(ticker):
        try:
            url = "https://www.sec.gov/files/company_tickers.json"
            headers = {"User-Agent": SEC_USER_AGENT}
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            cik = None
            for entry in data.values():
                if entry["ticker"].upper() == ticker.upper():
                    cik = str(entry["cik_str"]).zfill(10)
                    break
            if not cik:
                raise ValueError(f"Ticker '{ticker}' not found")

            url2 = f"https://data.sec.gov/submissions/CIK{cik}.json"
            resp2 = requests.get(url2, headers=headers, timeout=15)
            resp2.raise_for_status()
            subs = resp2.json()

            recent = subs["filings"]["recent"]
            doc_url = None
            for i, form in enumerate(recent["form"]):
                if form == "10-K":
                    acc = recent["accessionNumber"][i].replace("-", "")
                    doc_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{recent['primaryDocument'][i]}"
                    break
            if not doc_url:
                raise ValueError("No 10-K found")

            resp3 = requests.get(doc_url, headers=headers, timeout=30)
            resp3.raise_for_status()

            soup = BeautifulSoup(resp3.text, "html.parser")
            for tag in soup(["script", "style", "meta", "link"]):
                tag.decompose()
            clean = soup.get_text(separator="\n")
            lines = [l.strip() for l in clean.splitlines() if l.strip()]
            clean = "\n".join(lines)

            # Extract sections with fallback
            extracted = ""
            rf_pos = clean.lower().find("risk factors")
            if rf_pos != -1:
                extracted += clean[rf_pos:rf_pos + 50000] + "\n\n"

            mda_pos = clean.lower().find("management's discussion")
            if mda_pos == -1:
                mda_pos = clean.lower().find("management\u2019s discussion")
            if mda_pos != -1:
                extracted += clean[mda_pos:mda_pos + 50000]

            if len(extracted.strip()) < 500:
                mid = len(clean) // 4
                extracted = clean[mid:mid + 50000]

            return extracted.strip()
        except:
            return SAMPLE_FILING_TEXT

    # ── Chunking and retrieval ──
    def chunk_text(text, max_words=80, overlap=15):
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
        chunks = []
        for para in paragraphs:
            words = para.split()
            if len(words) <= max_words:
                chunks.append(para)
            else:
                for i in range(0, len(words), max_words - overlap):
                    chunks.append(" ".join(words[i:i + max_words]))
        return chunks

    def index_and_retrieve_setup(filing_text):
        chunks = chunk_text(filing_text)
        chunk_embs = embed_model.encode(chunks, normalize_embeddings=True)

        conn.rollback()
        cur.execute("DELETE FROM filing_chunks")
        for chunk, emb in zip(chunks, chunk_embs):
            cur.execute("INSERT INTO filing_chunks (chunk_text, embedding) VALUES (%s, %s::vector)",
                        (chunk, emb.tolist()))
        conn.commit()

        bm25 = BM25Okapi([c.lower().split() for c in chunks])
        return chunks, bm25

    def hybrid_retrieve(query, chunks, bm25, k=4, dense_weight=0.6):
        q_emb = embed_model.encode([query], normalize_embeddings=True)[0]
        cur.execute("SELECT chunk_text, 1 - (embedding <=> %s::vector) AS similarity FROM filing_chunks",
                    (q_emb.tolist(),))
        rows = cur.fetchall()
        dense_scores_by_text = {r[0]: r[1] for r in rows}

        bm25_scores = np.array(bm25.get_scores(query.lower().split()))
        bm25_scores = (bm25_scores - bm25_scores.min()) / (np.ptp(bm25_scores) + 1e-9)

        fused = []
        for i, chunk in enumerate(chunks):
            dense_score = dense_scores_by_text.get(chunk, 0)
            score = dense_weight * dense_score + (1 - dense_weight) * bm25_scores[i]
            fused.append((chunk, score))
        fused.sort(key=lambda x: -x[1])
        return fused[:k]

    # ── Agent nodes ──
    def run_pipeline(ticker, question):
        # Fetch and index
        filing = fetch_real_10k(ticker)
        chunks, bm25 = index_and_retrieve_setup(filing)

        # Retrieve
        retrieved = [c for c, _ in hybrid_retrieve(question, chunks, bm25, k=4)]

        # Risk tag
        tags = []
        for chunk in retrieved:
            result = risk_classifier(chunk)[0]
            top = max(result, key=lambda x: x["score"])
            tags.append({"chunk": chunk[:80], "label": top["label"], "score": round(top["score"], 3)})

        # NER
        entities = []
        for chunk in retrieved:
            for ent in ner_pipeline(chunk):
                entities.append({"text": ent["word"], "type": ent["entity_group"],
                                 "score": round(float(ent["score"]), 3)})
        seen = set()
        unique_entities = []
        for e in entities:
            key = (e["text"], e["type"])
            if key not in seen:
                seen.add(key)
                unique_entities.append(e)

        # Summarize
        joined = " ".join(retrieved)
        input_len = len(joined.split())
        max_len = min(120, max(30, input_len // 2))
        summary = summarize_text(joined, max_length=max_len, min_length=20)

        # Write
        context = "\n".join(f"- {c}" for c in retrieved)
        risk_lines = "\n".join(f"- {t['label']} (confidence {t['score']})" for t in tags)
        write_prompt = f"""You are a financial analyst assistant. Using ONLY the source
excerpts below, write a short risk report (4-6 sentences) answering the question.
Every claim must be traceable to the excerpts. Do not invent numbers or facts.

Question: {question}

Source excerpts:
{context}

Detected risk categories:
{risk_lines}

Write the report now:"""
        draft = run_llm(write_prompt, max_new_tokens=250)

        # Critique loop
        retry_count = 0
        max_retries = 2
        critique = ""
        while retry_count < max_retries:
            retry_count += 1
            critique_prompt = f"""You are a strict fact-checking editor. Compare the DRAFT REPORT
against the SOURCE EXCERPTS. Reply with exactly one line starting with PASS or FAIL,
followed by a one-sentence reason. FAIL if the draft states any fact, number, or
claim not present in the source excerpts.

Source excerpts:
{chr(10).join(retrieved)}

Draft report:
{draft}

Verdict:"""
            critique = run_llm(critique_prompt, max_new_tokens=80)

            if critique.strip().upper().startswith("PASS"):
                break

            # Retry: re-retrieve and rewrite
            retrieved = [c for c, _ in hybrid_retrieve(question, chunks, bm25, k=4)]
            context = "\n".join(f"- {c}" for c in retrieved)
            draft = run_llm(write_prompt, max_new_tokens=250)

        return {
            "report": draft,
            "critic_verdict": critique,
            "risk_tags": tags,
            "entities": unique_entities[:10],
            "retries": retry_count - 1,
            "chunks_retrieved": len(retrieved),
            "filing_chars": len(filing),
        }

    # Store everything
    pipeline_components["run_pipeline"] = run_pipeline
    pipeline_ready = True
    print("Pipeline ready!")


# ═══ API ENDPOINTS ═══

@app.get("/")
def home():
    """Serve the frontend."""
    return FileResponse("static/index.html")


@app.get("/health")
def health():
    """Health check endpoint."""
    return HealthResponse(status="ok", models_loaded=pipeline_ready)


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    """Main endpoint — analyze a company's filing."""
    if not pipeline_ready:
        raise HTTPException(status_code=503, detail="Pipeline not ready. Models still loading.")

    start = time.time()
    try:
        result = pipeline_components["run_pipeline"](req.ticker, req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    elapsed = time.time() - start

    return AnalyzeResponse(
        ticker=req.ticker.upper(),
        question=req.question,
        report=result["report"],
        critic_verdict=result["critic_verdict"],
        risk_tags=result["risk_tags"],
        entities=result["entities"],
        retries=result["retries"],
        latency_seconds=round(elapsed, 1),
        chunks_retrieved=result["chunks_retrieved"],
        filing_chars=result["filing_chars"],
    )
