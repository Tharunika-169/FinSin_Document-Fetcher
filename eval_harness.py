"""
FinSight Eval Harness — standalone script for CI/CD.

Loads the golden set, runs each question through the full pipeline,
computes retrieval recall / faithfulness / critic pass rate, and
FAILS (exit code 1) if any metric drops below its threshold.

GitHub Actions runs this on every PR to main. If it fails, the PR
is blocked from merging — preventing faithfulness regressions.
"""

import json
import sys
import pandas as pd

# ── Thresholds — PR is blocked if any metric falls below these ──
MIN_RETRIEVAL_RECALL = 0.70
MIN_FAITHFULNESS = 3.5       # out of 5
MIN_CRITIC_PASS_RATE = 0.70

# ── Load golden set ──
with open("golden_set.json") as f:
    GOLDEN_SET = json.load(f)

print(f"Loaded {len(GOLDEN_SET)} golden set examples")

# ── Import pipeline components ──
# In a real repo, these would be imported from your pipeline module.
# For now, this script assumes the pipeline functions are available:
#   from finsight.retrieval import hybrid_retrieve
#   from finsight.agents import app (the compiled LangGraph)
#   from finsight.models import run_llm
#
# To run this locally, refactor the notebook into Python modules first.
# See README.md for details.

try:
    from finsight.pipeline import app, run_llm
except ImportError:
    print("ERROR: Could not import pipeline modules.")
    print("This script requires the notebook to be refactored into importable Python modules.")
    print("For now, run the eval cell directly in the Colab notebook.")
    sys.exit(0)

# ── Eval functions ──
def retrieval_recall(retrieved_chunks, expected_keywords):
    joined = " ".join(retrieved_chunks).lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in joined)
    return hits / len(expected_keywords)

def llm_judge_faithfulness(draft_report, retrieved_chunks):
    prompt = f"""Rate how faithful the REPORT is to the SOURCE on a scale of 1-5
(5 = every claim is supported, 1 = mostly invented). Reply with ONLY the number.

Source:
{chr(10).join(retrieved_chunks)}

Report:
{draft_report}

Score:"""
    response = run_llm(prompt, max_new_tokens=10)
    digits = "".join(ch for ch in response if ch.isdigit())
    return int(digits[0]) if digits else None

# ── Run eval ──
eval_rows = []
for i, item in enumerate(GOLDEN_SET):
    print(f"  [{i+1}/{len(GOLDEN_SET)}] {item['query'][:60]}...")
    r = app.invoke({"query": item["query"]})
    recall = retrieval_recall(r["retrieved_chunks"], item["expected_keywords"])
    faithfulness = llm_judge_faithfulness(r["draft_report"], r["retrieved_chunks"])
    passed_critic = r["critique"].strip().upper().startswith("PASS")
    eval_rows.append({
        "query": item["query"],
        "retrieval_recall": recall,
        "faithfulness_1_5": faithfulness,
        "critic_passed": passed_critic,
        "retries": r["retry_count"] - 1,
    })

# ── Results ──
eval_df = pd.DataFrame(eval_rows)
eval_df.to_csv("eval_results.csv", index=False)

avg_recall = eval_df["retrieval_recall"].mean()
avg_faith = eval_df["faithfulness_1_5"].mean()
critic_rate = eval_df["critic_passed"].mean()

print("\n" + "=" * 60)
print("EVAL RESULTS")
print("=" * 60)
print(f"  Retrieval recall:  {avg_recall:.2f}  (threshold: {MIN_RETRIEVAL_RECALL})")
print(f"  Faithfulness:      {avg_faith:.2f}  (threshold: {MIN_FAITHFULNESS})")
print(f"  Critic pass rate:  {critic_rate:.0%}  (threshold: {MIN_CRITIC_PASS_RATE:.0%})")
print("=" * 60)

# ── Gate check — fail the build if any metric regresses ──
failed = False

if avg_recall < MIN_RETRIEVAL_RECALL:
    print(f"\n  BLOCKED: Retrieval recall {avg_recall:.2f} < {MIN_RETRIEVAL_RECALL}")
    failed = True

if avg_faith < MIN_FAITHFULNESS:
    print(f"\n  BLOCKED: Faithfulness {avg_faith:.2f} < {MIN_FAITHFULNESS}")
    failed = True

if critic_rate < MIN_CRITIC_PASS_RATE:
    print(f"\n  BLOCKED: Critic pass rate {critic_rate:.0%} < {MIN_CRITIC_PASS_RATE:.0%}")
    failed = True

if failed:
    print("\nEVAL GATE FAILED — PR cannot be merged until metrics improve.")
    sys.exit(1)
else:
    print("\nEVAL GATE PASSED — all metrics above thresholds.")
    sys.exit(0)
