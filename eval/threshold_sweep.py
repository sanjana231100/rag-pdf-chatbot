"""
Sweep the retrieval-confidence fallback threshold on the golden Q&A set.

Confidence scoring only uses the local embedding model, so this costs zero Groq tokens.

The original golden set has 7 no-answer questions, too few for a tuning split and a
held-out split. This script adds the labeled out-of-scope questions in
eval/oos_questions.json, chooses a threshold on a tuning split, and reports the
same threshold on a held-out split.

Run from the project root (knowledge base must be seeded):

    python eval/threshold_sweep.py
"""

import json
import os
import random
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from src.vectorstore import load_knowledge_base
from src.confidence import score_retrieval_confidence, CONFIDENCE_THRESHOLD

GOLDEN_QA_PATH = os.path.join(ROOT, "eval", "golden_qa.json")
OOS_PATH = os.path.join(ROOT, "eval", "oos_questions.json")
RESULTS_DIR = os.path.join(ROOT, "eval", "results")
SPLIT_SEED = 7


def load_questions():
    with open(GOLDEN_QA_PATH) as f:
        golden = json.load(f)
    with open(OOS_PATH) as f:
        oos = json.load(f)

    rows = []
    for qa in golden:
        rows.append({
            "id": f"golden-{qa['id']}",
            "source": "golden_qa",
            "difficulty": qa["difficulty"],
            "answerable": qa["difficulty"] != "no_answer",
            "question": qa["question"],
        })
    for qa in oos:
        rows.append({
            "id": qa["id"],
            "source": "oos_questions",
            "difficulty": qa["label"],
            "answerable": False,
            "question": qa["question"],
        })
    return rows


def split_questions(rows, seed=SPLIT_SEED):
    """Stratified 50/50 split. Tune is used to pick the threshold; held-out is only for reporting."""
    rng = random.Random(seed)
    tune, held = [], []
    for answerable in (True, False):
        group = [r for r in rows if r["answerable"] is answerable]
        group = sorted(group, key=lambda r: str(r["id"]))
        rng.shuffle(group)
        cut = len(group) // 2
        tune.extend(group[:cut])
        held.extend(group[cut:])
    return tune, held


def score_threshold(rows, threshold):
    answerable = [r for r in rows if r["answerable"]]
    no_answer = [r for r in rows if not r["answerable"]]
    correct_refusals = sum(1 for r in no_answer if r["confidence"] < threshold)
    false_refusals = sum(1 for r in answerable if r["confidence"] < threshold)
    no_answer_rate = correct_refusals / len(no_answer) if no_answer else 0.0
    answerable_keep = 1 - (false_refusals / len(answerable) if answerable else 0.0)
    return {
        "threshold": threshold,
        "n_answerable": len(answerable),
        "n_no_answer": len(no_answer),
        "correct_refusals": correct_refusals,
        "missed_no_answer": len(no_answer) - correct_refusals,
        "false_refusals": false_refusals,
        "balanced_accuracy": round(0.5 * no_answer_rate + 0.5 * answerable_keep, 4),
    }


def sweep_thresholds(rows):
    thresholds = sorted({round(t / 100, 2) for t in range(0, 81, 1)} | {r["confidence"] for r in rows})
    return [score_threshold(rows, t) for t in thresholds]


def pick_threshold(sweep):
    return max(sweep, key=lambda s: (s["balanced_accuracy"], -s["false_refusals"], -s["threshold"]))


def main():
    vectorstore = load_knowledge_base()
    if vectorstore is None:
        print("Knowledge base not found. Run: python scripts/seed_knowledge_base.py")
        return

    rows = load_questions()
    golden_no_answer = sum(1 for r in rows if r["source"] == "golden_qa" and not r["answerable"])
    print(
        f"Golden no-answer questions: {golden_no_answer}. "
        "That is too few for a tuning split and a held-out split, so labeled "
        "out-of-scope questions from eval/oos_questions.json are included."
    )

    for row in rows:
        row["confidence"] = score_retrieval_confidence(vectorstore, row["question"])

    tune, held = split_questions(rows)
    tune_sweep = sweep_thresholds(tune)
    chosen = pick_threshold(tune_sweep)
    current_tune = score_threshold(tune, CONFIDENCE_THRESHOLD)
    chosen_held = score_threshold(held, chosen["threshold"])
    current_held = score_threshold(held, CONFIDENCE_THRESHOLD)

    print(f"\nTune split: {len(tune)} questions "
          f"({sum(1 for r in tune if r['answerable'])} answerable, "
          f"{sum(1 for r in tune if not r['answerable'])} no-answer/out-of-scope)")
    print(f"Held-out split: {len(held)} questions "
          f"({sum(1 for r in held if r['answerable'])} answerable, "
          f"{sum(1 for r in held if not r['answerable'])} no-answer/out-of-scope)")

    print("\nTune confidence:")
    for label, group in (("answerable", [r for r in tune if r["answerable"]]),
                         ("no-answer", [r for r in tune if not r["answerable"]])):
        print(f"  {label:<12} min={min(r['confidence'] for r in group):.3f}  "
              f"max={max(r['confidence'] for r in group):.3f}")

    print(f"\n{'threshold':>10} {'refused no-ans':>15} {'false refusals':>15} {'bal. acc':>9}")
    shown = [
        s for s in tune_sweep
        if abs(s["threshold"] * 100 - round(s["threshold"] * 100)) < 1e-6 and round(s["threshold"] * 100) % 5 == 0
    ]
    for s in shown:
        marks = []
        if abs(s["threshold"] - CONFIDENCE_THRESHOLD) < 1e-9:
            marks.append("current")
        if abs(s["threshold"] - chosen["threshold"]) < 1e-9:
            marks.append("chosen on tune")
        mark = f"  <- {', '.join(marks)}" if marks else ""
        print(f"{s['threshold']:>10.2f} {s['correct_refusals']:>9}/{s['n_no_answer']:<5} "
              f"{s['false_refusals']:>9}/{s['n_answerable']:<5} {s['balanced_accuracy']:>9.3f}{mark}")

    print(f"\nChosen on tune: threshold={chosen['threshold']:.3f} "
          f"(refuses {chosen['correct_refusals']}/{chosen['n_no_answer']} no-answer, "
          f"{chosen['false_refusals']}/{chosen['n_answerable']} answerable, "
          f"bal. acc {chosen['balanced_accuracy']:.3f})")
    print(f"Current {CONFIDENCE_THRESHOLD:.2f} on tune: "
          f"refuses {current_tune['correct_refusals']}/{current_tune['n_no_answer']} no-answer, "
          f"{current_tune['false_refusals']}/{current_tune['n_answerable']} answerable, "
          f"bal. acc {current_tune['balanced_accuracy']:.3f}")
    print(f"Held-out at chosen {chosen['threshold']:.3f}: "
          f"refuses {chosen_held['correct_refusals']}/{chosen_held['n_no_answer']} no-answer, "
          f"{chosen_held['false_refusals']}/{chosen_held['n_answerable']} answerable, "
          f"bal. acc {chosen_held['balanced_accuracy']:.3f}")
    print(f"Held-out at current {CONFIDENCE_THRESHOLD:.2f}: "
          f"refuses {current_held['correct_refusals']}/{current_held['n_no_answer']} no-answer, "
          f"{current_held['false_refusals']}/{current_held['n_answerable']} answerable, "
          f"bal. acc {current_held['balanced_accuracy']:.3f}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "timestamp": datetime.now().isoformat(),
        "current_threshold": CONFIDENCE_THRESHOLD,
        "split_seed": SPLIT_SEED,
        "golden_no_answer": golden_no_answer,
        "oos_questions": sum(1 for r in rows if r["source"] == "oos_questions"),
        "note": (
            "The golden set has too few no-answer questions for a meaningful split, "
            "so labeled out-of-scope questions were added. The threshold is chosen on "
            "the tune split only. Held-out numbers are the ones to quote."
        ),
        "tune": {
            "n": len(tune),
            "chosen": chosen,
            "current": current_tune,
        },
        "held_out": {
            "n": len(held),
            "chosen": chosen_held,
            "current": current_held,
        },
        "tune_sweep": tune_sweep,
        "questions": rows,
        "tune_ids": [r["id"] for r in tune],
        "held_out_ids": [r["id"] for r in held],
    }
    json_path = os.path.join(RESULTS_DIR, f"threshold_sweep_{stamp}.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    lines = [
        "# Confidence threshold sweep",
        "",
        report["note"],
        "",
        f"Tune split: {len(tune)} questions. Held-out split: {len(held)} questions. Seed {SPLIT_SEED}.",
        "",
        "| Split | Threshold | Correct refusals | False refusals | Balanced accuracy |",
        "|---|---|---|---|---|",
        f"| tune | {chosen['threshold']:.3f} (chosen) | {chosen['correct_refusals']}/{chosen['n_no_answer']} | "
        f"{chosen['false_refusals']}/{chosen['n_answerable']} | {chosen['balanced_accuracy']:.3f} |",
        f"| tune | {CONFIDENCE_THRESHOLD:.2f} (current) | {current_tune['correct_refusals']}/{current_tune['n_no_answer']} | "
        f"{current_tune['false_refusals']}/{current_tune['n_answerable']} | {current_tune['balanced_accuracy']:.3f} |",
        f"| held-out | {chosen['threshold']:.3f} (chosen) | {chosen_held['correct_refusals']}/{chosen_held['n_no_answer']} | "
        f"{chosen_held['false_refusals']}/{chosen_held['n_answerable']} | {chosen_held['balanced_accuracy']:.3f} |",
        f"| held-out | {CONFIDENCE_THRESHOLD:.2f} (current) | {current_held['correct_refusals']}/{current_held['n_no_answer']} | "
        f"{current_held['false_refusals']}/{current_held['n_answerable']} | {current_held['balanced_accuracy']:.3f} |",
    ]
    md_path = os.path.join(RESULTS_DIR, f"threshold_sweep_{stamp}.md")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Saved: {json_path}\n       {md_path}")


if __name__ == "__main__":
    main()
