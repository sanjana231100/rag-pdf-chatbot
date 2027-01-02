"""
End-to-end evaluation of the RAG pipeline on the 50-question golden set.

Run from the project root:

    python eval/run_eval.py                  # resumes the latest unfinished run, or starts one
    python eval/run_eval.py --fresh          # start a new run
    python eval/run_eval.py --threshold 0.25 # override the fallback threshold for a new run
    python eval/run_eval.py --report RUN_DIR # rebuild the report from a run's progress file

Passing --backend or --dataset runs the newer eval in eval/e2e_eval.py:

    python eval/run_eval.py --backend local --dataset golden
    python eval/run_eval.py --backend groq --dataset techqa
    LLM_BACKEND=local python eval/run_eval.py --dataset golden

Requires a seeded knowledge base (python scripts/seed_knowledge_base.py) and GROQ_API_KEY in .env.
Set JUDGE_MODEL in .env to judge with a different Groq model than the generator.

Each question is checkpointed to eval/results/run_<timestamp>/progress.jsonl as soon as it is
scored. When Groq's daily limit is hit the run stops cleanly; rerun the same command later and
it picks up where it left off.

Metrics:
    answerable questions  correctness (LLM judge vs golden answer), false refusals
    no-answer questions   correct refusals
    answered responses    claim support (share of claims backed by the retrieved chunks),
                          unsupported-answer rate (any claim not backed)
    latency               pipeline time per question (confidence + retrieval + generation),
                          judge calls excluded
"""

import argparse
import glob
import json
import os
import re
import statistics
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_groq import ChatGroq

from src.confidence import CONFIDENCE_THRESHOLD, build_fallback_response, score_retrieval_confidence
from src.rag_chain import LLM_MODEL, ask, build_rag_chain
from src.citation_verifier import extract_claims
from src.vectorstore import load_knowledge_base

load_dotenv()

GOLDEN_QA_PATH = os.path.join(ROOT, "eval", "golden_qa.json")
RESULTS_DIR = os.path.join(ROOT, "eval", "results")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", LLM_MODEL)
MAX_SHORT_WAIT_S = 90

REFUSAL_PATTERN = re.compile(r"could not find|couldn't find|cannot find|can't find", re.IGNORECASE)


class RateLimitHit(Exception):
    pass


def _is_rate_limit(e: Exception) -> bool:
    text = str(e).lower()
    return type(e).__name__ == "RateLimitError" or "429" in text or "rate_limit" in text or "rate limit" in text


def _retry_after_seconds(e: Exception):
    m = re.search(r"try again in\s+((?:\d+h)?(?:\d+m)?(?:[\d.]+s)?|[\d.]+ms)", str(e))
    if not m:
        return None
    s = m.group(1)
    if s.endswith("ms") and "m" not in s[:-2]:
        return float(s[:-2]) / 1000
    total = 0.0
    for value, unit in re.findall(r"([\d.]+)([hms])", s):
        total += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total


def with_rate_limit(fn, *args, **kwargs):
    for attempt in range(6):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if not _is_rate_limit(e):
                raise
            wait = _retry_after_seconds(e)
            if wait is not None and wait <= MAX_SHORT_WAIT_S and attempt < 5:
                print(f"       rate limited, waiting {wait:.0f}s")
                time.sleep(wait + 1)
                continue
            raise RateLimitHit(str(e)) from e


def judge_llm():
    return ChatGroq(model=JUDGE_MODEL, temperature=0, api_key=os.getenv("GROQ_API_KEY"))


def _invoke(llm, prompt):
    return with_rate_limit(llm.invoke, prompt).content.strip()


def judge_correctness(question, golden, generated, llm):
    prompt = f"""You are an objective evaluator. Score how well the generated answer matches
the golden answer for the question.

Question: {question}
Golden answer: {golden}
Generated answer: {generated}

Scoring:
- 1.0: correct and complete
- 0.7: mostly correct, minor gaps
- 0.5: partially correct
- 0.3: right topic, wrong details
- 0.0: wrong, or claims the information is unavailable

Respond with ONLY a number between 0.0 and 1.0."""
    for _ in range(2):
        raw = _invoke(llm, prompt)
        m = re.search(r"\d*\.?\d+", raw)
        if m:
            return max(0.0, min(1.0, float(m.group())))
    return None


def judge_grounding(answer, source_docs, llm):
    claims = extract_claims(answer) or [answer.strip()]
    context = "\n\n".join(f"[Chunk {i + 1}]\n{d.page_content}" for i, d in enumerate(source_docs))
    claim_list = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
    prompt = f"""You are checking whether an answer is grounded in retrieved context.

Context:
{context}

Claims from the answer:
{claim_list}

For each claim, decide if the context directly supports it. Reasonable arithmetic or
restatement of facts in the context counts as supported. Anything not stated or implied
by the context is unsupported.

Respond with ONLY JSON in this form:
{{"claims": [{{"n": 1, "supported": true}}, {{"n": 2, "supported": false}}]}}"""
    for _ in range(2):
        raw = _invoke(llm, prompt)
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            continue
        try:
            verdicts = json.loads(m.group())["claims"]
            flags = [bool(v["supported"]) for v in verdicts][: len(claims)]
            if len(flags) == len(claims):
                return {"num_claims": len(claims), "supported_claims": sum(flags), "claim_flags": flags}
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return None


def latest_unfinished_run(total):
    runs = sorted(glob.glob(os.path.join(RESULTS_DIR, "run_*")))
    for run_dir in reversed(runs):
        done = load_progress(run_dir)
        if len(done) < total:
            return run_dir
    return None


def load_progress(run_dir):
    path = os.path.join(run_dir, "progress.jsonl")
    if not os.path.exists(path):
        return {}
    rows = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def evaluate_question(qa, vectorstore, chain, llm, threshold):
    question, golden, difficulty = qa["question"], qa["golden_answer"], qa["difficulty"]
    answerable = difficulty != "no_answer"

    start = time.perf_counter()
    confidence = score_retrieval_confidence(vectorstore, question)
    is_fallback = confidence < threshold
    if is_fallback:
        result = build_fallback_response(question, confidence)
        source_docs = []
    else:
        result = with_rate_limit(ask, chain, question, session_id=f"eval_{qa['id']}_{time.time()}")
        source_docs = result["source_documents"]
    pipeline_ms = (time.perf_counter() - start) * 1000
    generated = result["answer"]

    refused = is_fallback or bool(REFUSAL_PATTERN.search(generated))

    row = {
        "id": qa["id"],
        "difficulty": difficulty,
        "answerable": answerable,
        "question": question,
        "golden": golden,
        "generated": generated,
        "confidence": round(confidence, 3),
        "is_fallback": is_fallback,
        "refused": refused,
        "pipeline_ms": round(pipeline_ms, 1),
        "correctness": None,
        "grounding": None,
        "judge_failed": False,
    }

    if not answerable:
        row["correctness"] = 1.0 if refused else 0.0
    elif refused:
        row["correctness"] = 0.0
    else:
        row["correctness"] = judge_correctness(question, golden, generated, llm)
        row["judge_failed"] |= row["correctness"] is None

    if not refused and source_docs:
        row["grounding"] = judge_grounding(generated, source_docs, llm)
        row["judge_failed"] |= row["grounding"] is None

    return row


def pct(n, d):
    return round(100 * n / d, 1) if d else None


def build_report(run_dir, meta):
    rows = sorted(load_progress(run_dir).values(), key=lambda r: r["id"])
    answerable = [r for r in rows if r["answerable"]]
    no_answer = [r for r in rows if not r["answerable"]]
    scored = [r for r in answerable if r["correctness"] is not None]
    answered = [r for r in rows if not r["refused"]]
    grounded = [r for r in answered if r["grounding"]]

    by_difficulty = {}
    for r in rows:
        by_difficulty.setdefault(r["difficulty"], []).append(r)

    claim_total = sum(r["grounding"]["num_claims"] for r in grounded)
    claim_supported = sum(r["grounding"]["supported_claims"] for r in grounded)
    unsupported_answers = sum(1 for r in grounded if r["grounding"]["supported_claims"] < r["grounding"]["num_claims"])
    llm_path_ms = [r["pipeline_ms"] for r in rows if not r["is_fallback"]]

    report = {
        "meta": meta,
        "completed": len(rows),
        "answerable": {
            "n": len(answerable),
            "correctness_mean": round(statistics.mean(r["correctness"] for r in scored), 3) if scored else None,
            "correct_at_0.7": sum(1 for r in scored if r["correctness"] >= 0.7),
            "false_refusals": sum(1 for r in answerable if r["refused"]),
            "false_refusals_from_threshold": sum(1 for r in answerable if r["is_fallback"]),
        },
        "no_answer": {
            "n": len(no_answer),
            "correct_refusals": sum(1 for r in no_answer if r["refused"]),
        },
        "grounding": {
            "answered_responses": len(answered),
            "judged": len(grounded),
            "claim_support_pct": pct(claim_supported, claim_total),
            "unsupported_answer_pct": pct(unsupported_answers, len(grounded)),
        },
        "latency_ms": {
            "p50_all": round(statistics.median(r["pipeline_ms"] for r in rows), 1) if rows else None,
            "p50_llm_path": round(statistics.median(llm_path_ms), 1) if llm_path_ms else None,
            "p95_llm_path": round(sorted(llm_path_ms)[int(0.95 * (len(llm_path_ms) - 1))], 1) if llm_path_ms else None,
        },
        "by_difficulty": {
            d: {
                "n": len(rs),
                "correctness_mean": round(statistics.mean(r["correctness"] for r in rs if r["correctness"] is not None), 3)
                if any(r["correctness"] is not None for r in rs) else None,
                "refused": sum(1 for r in rs if r["refused"]),
            }
            for d, rs in by_difficulty.items()
        },
        "judge_failures": sum(1 for r in rows if r["judge_failed"]),
        "results": rows,
    }

    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    a, na, g, lat = report["answerable"], report["no_answer"], report["grounding"], report["latency_ms"]
    lines = [
        f"# RAG eval: {os.path.basename(run_dir)}",
        "",
        f"Generator: {meta['generator_model']} | Judge: {meta['judge_model']} | Fallback threshold: {meta['threshold']}",
        f"Completed: {len(rows)}/{meta['total_questions']}",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Answer correctness, answerable (mean) | {a['correctness_mean']} |",
        f"| Answerable scored >= 0.7 | {a['correct_at_0.7']}/{a['n']} |",
        f"| False refusals (answerable refused) | {a['false_refusals']}/{a['n']} ({a['false_refusals_from_threshold']} from threshold) |",
        f"| Correct refusals (no-answer) | {na['correct_refusals']}/{na['n']} |",
        f"| Claim support (answered responses) | {g['claim_support_pct']}% |",
        f"| Answers with any unsupported claim | {g['unsupported_answer_pct']}% of {g['judged']} |",
        f"| Pipeline latency p50, LLM path | {lat['p50_llm_path']} ms |",
        f"| Pipeline latency p95, LLM path | {lat['p95_llm_path']} ms |",
        f"| Judge failures | {report['judge_failures']} |",
        "",
        "| Difficulty | n | Correctness | Refused |",
        "|---|---|---|---|",
    ]
    for d, s in report["by_difficulty"].items():
        lines.append(f"| {d} | {s['n']} | {s['correctness_mean']} | {s['refused']} |")
    with open(os.path.join(run_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\nReport: {os.path.join(run_dir, 'report.md')}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true", help="start a new run instead of resuming")
    parser.add_argument("--threshold", type=float, default=None, help="fallback threshold for a new run")
    parser.add_argument("--report", metavar="RUN_DIR", help="rebuild the report for an existing run and exit")
    args = parser.parse_args()

    with open(GOLDEN_QA_PATH) as f:
        golden_qa = json.load(f)

    if args.report:
        with open(os.path.join(args.report, "meta.json")) as f:
            build_report(args.report, json.load(f))
        return

    run_dir = None if args.fresh else latest_unfinished_run(len(golden_qa))
    if run_dir:
        with open(os.path.join(run_dir, "meta.json")) as f:
            meta = json.load(f)
        if args.threshold is not None and args.threshold != meta["threshold"]:
            print(f"Run {run_dir} uses threshold {meta['threshold']}. Use --fresh to start a run at {args.threshold}.")
            return
        print(f"Resuming {run_dir}")
    else:
        run_dir = os.path.join(RESULTS_DIR, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(run_dir, exist_ok=True)
        meta = {
            "started": datetime.now().isoformat(),
            "threshold": args.threshold if args.threshold is not None else CONFIDENCE_THRESHOLD,
            "generator_model": LLM_MODEL,
            "judge_model": JUDGE_MODEL,
            "total_questions": len(golden_qa),
        }
        with open(os.path.join(run_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Starting {run_dir}")

    done = load_progress(run_dir)
    todo = [qa for qa in golden_qa if qa["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go | threshold {meta['threshold']} | judge {meta['judge_model']}")

    if todo:
        vectorstore = load_knowledge_base()
        if vectorstore is None:
            print("Knowledge base not found. Run: python scripts/seed_knowledge_base.py")
            return
        kb = vectorstore.get()
        chunks = [Document(page_content=pc, metadata=m) for pc, m in zip(kb["documents"], kb["metadatas"])]
        chain = build_rag_chain(vectorstore, chunks)
        llm = judge_llm()

        progress_path = os.path.join(run_dir, "progress.jsonl")
        for qa in todo:
            print(f"[Q{qa['id']:02d}] ({qa['difficulty']}) {qa['question'][:60]}")
            try:
                row = evaluate_question(qa, vectorstore, chain, llm, meta["threshold"])
            except RateLimitHit as e:
                print(f"\nGroq rate limit reached: {str(e)[:200]}")
                print(f"Progress saved ({len(load_progress(run_dir))}/{len(golden_qa)}). "
                      "Rerun `python eval/run_eval.py` after the limit resets to continue.")
                sys.exit(2)
            with open(progress_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            g = row["grounding"]
            ground = f"{g['supported_claims']}/{g['num_claims']} claims" if g else "-"
            print(f"       conf={row['confidence']:.3f} refused={row['refused']} "
                  f"correct={row['correctness']} grounding={ground} {row['pipeline_ms']:.0f}ms")

    build_report(run_dir, meta)


if __name__ == "__main__":
    flags = {a.split("=")[0] for a in sys.argv[1:]}
    e2e_flags = {"--backend", "--dataset", "--model", "--configs", "--resume", "--rescore", "--dry-run"}
    e2e_report = "--report" in flags and any(
        os.path.exists(os.path.join(a.split("=")[-1], "items.jsonl")) for a in sys.argv[1:])
    if flags & e2e_flags or e2e_report:
        from eval.e2e_eval import main as e2e_main

        sys.exit(e2e_main())
    else:
        main()
