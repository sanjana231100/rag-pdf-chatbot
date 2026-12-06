"""
Sweep the retrieval-confidence fallback threshold on the golden Q&A set.

Confidence scoring only uses the local embedding model, so this costs zero Groq tokens.
For each threshold it counts how many no-answer questions get correctly refused
and how many answerable questions get wrongly refused.

Run from the project root (knowledge base must be seeded):

    python eval/threshold_sweep.py

Note: picking the threshold here and then reporting run_eval.py on the same 50
questions means the threshold is tuned on the eval set. Say so if you report it.
"""

import json
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from src.vectorstore import load_knowledge_base
from src.confidence import score_retrieval_confidence, CONFIDENCE_THRESHOLD

GOLDEN_QA_PATH = os.path.join(ROOT, "eval", "golden_qa.json")
RESULTS_DIR = os.path.join(ROOT, "eval", "results")


def main():
    with open(GOLDEN_QA_PATH) as f:
        golden = json.load(f)

    vectorstore = load_knowledge_base()
    if vectorstore is None:
        print("Knowledge base not found. Run: python scripts/seed_knowledge_base.py")
        return

    rows = []
    for qa in golden:
        conf = score_retrieval_confidence(vectorstore, qa["question"])
        rows.append({
            "id": qa["id"],
            "difficulty": qa["difficulty"],
            "answerable": qa["difficulty"] != "no_answer",
            "confidence": conf,
            "question": qa["question"],
        })

    answerable = [r for r in rows if r["answerable"]]
    no_answer = [r for r in rows if not r["answerable"]]

    thresholds = sorted({round(t / 100, 2) for t in range(0, 81, 1)} | {r["confidence"] for r in rows})
    sweep = []
    for t in thresholds:
        correct_refusals = sum(1 for r in no_answer if r["confidence"] < t)
        false_refusals = sum(1 for r in answerable if r["confidence"] < t)
        sweep.append({
            "threshold": t,
            "correct_refusals": correct_refusals,
            "missed_no_answer": len(no_answer) - correct_refusals,
            "false_refusals": false_refusals,
            "balanced_accuracy": round(
                0.5 * (correct_refusals / len(no_answer)) + 0.5 * (1 - false_refusals / len(answerable)), 4
            ),
        })

    best = max(sweep, key=lambda s: (s["balanced_accuracy"], -s["false_refusals"]))

    print(f"\nConfidence by question type ({len(answerable)} answerable, {len(no_answer)} no-answer)")
    print("-" * 64)
    print(f"  answerable  min={min(r['confidence'] for r in answerable):.3f}  "
          f"max={max(r['confidence'] for r in answerable):.3f}")
    print(f"  no-answer   min={min(r['confidence'] for r in no_answer):.3f}  "
          f"max={max(r['confidence'] for r in no_answer):.3f}")

    print("\nLowest-confidence answerable questions:")
    for r in sorted(answerable, key=lambda r: r["confidence"])[:8]:
        print(f"  {r['confidence']:.3f}  Q{r['id']:<3} {r['difficulty']:<16} {r['question'][:50]}")
    print("Highest-confidence no-answer questions:")
    for r in sorted(no_answer, key=lambda r: -r["confidence"]):
        print(f"  {r['confidence']:.3f}  Q{r['id']:<3} {r['question'][:50]}")

    print(f"\n{'threshold':>10} {'refused no-ans':>15} {'false refusals':>15} {'bal. acc':>9}")
    shown = [
        s for s in sweep
        if abs(s["threshold"] * 100 - round(s["threshold"] * 100)) < 1e-6 and round(s["threshold"] * 100) % 5 == 0
    ]
    for s in shown:
        mark = "  <- current" if abs(s["threshold"] - CONFIDENCE_THRESHOLD) < 1e-9 else ""
        print(f"{s['threshold']:>10.2f} {s['correct_refusals']:>9}/{len(no_answer):<5} "
              f"{s['false_refusals']:>9}/{len(answerable):<5} {s['balanced_accuracy']:>9.3f}{mark}")

    print(f"\nBest balanced accuracy: threshold={best['threshold']:.3f} "
          f"(refuses {best['correct_refusals']}/{len(no_answer)} no-answer, "
          f"{best['false_refusals']}/{len(answerable)} answerable)")
    print(f"Current CONFIDENCE_THRESHOLD in src/confidence.py: {CONFIDENCE_THRESHOLD}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"threshold_sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump({"current_threshold": CONFIDENCE_THRESHOLD, "best": best, "sweep": sweep, "questions": rows}, f, indent=2)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
