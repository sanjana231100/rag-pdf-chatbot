"""
End-to-end answer eval: correctness, grounding, citations, refusals and latency.

    python eval/run_eval.py --backend local --dataset golden
    python eval/run_eval.py --backend groq --dataset techqa

Without --backend, LLM_BACKEND picks the backend (groq when unset).

Each question runs through the app's pipeline: confidence gate, retrieval and
generation with the app prompt. Scoring is local and identical for every
backend, so a run makes at most one model call per question and config.

Results go to eval/results/e2e/<backend>_<model>/<dataset>_<timestamp>/.
items.jsonl gets one line as soon as each item finishes. Rerunning the same
command resumes an unfinished run for that model and those settings.
"""

import argparse
import glob
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from langchain_core.retrievers import BaseRetriever

from eval import e2e_data, scorers
from eval.metrics import bootstrap_ci, mean_ci, paired_bootstrap, percentile, precision_recall, rate
from eval.pacing import FREE_RPM, FREE_TPM, PacedChat, Pacer, StopRun
from src.citation_verifier import verify_sources
from src.confidence import CONFIDENCE_THRESHOLD, build_fallback_response, score_retrieval_confidence
from src.hybrid_retriever import build_bm25_index, chunk_key
from src.llm import LOCAL_MAX_TOKENS, backend_name, get_chat_model, model_name
from src.rag_chain import HybridRetriever, answer_from_context, ask, build_rag_chain, drop_session, new_session_id

RESULTS_DIR = os.path.join(ROOT, "eval", "results", "e2e")
TOP_K = 5
CONFIGS = ("hybrid", "dense", "oracle")
MAX_APP_CITATION_CALLS = TOP_K * 3
GROQ_OPTIONS = {"max_retries": 0, "timeout": 120}


class DenseRetriever(BaseRetriever):
    vectorstore: object

    def _get_relevant_documents(self, query, *, run_manager=None):
        return self.vectorstore.similarity_search(query, k=TOP_K)


def hardware():
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), cpu)
    except OSError:
        pass
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "platform": platform.platform()}


def git_sha():
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    try:
        sha = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--", "src", "eval/*.py", "eval/scorer_config.json")
        return (sha + ("-dirty" if dirty else "")) or None
    except OSError:
        return None


def oracle_context(item, chunks, covered, embedder):
    """Up to TOP_K chunks from the gold source, closest to the question first."""
    gold = [c for c in chunks if item["gold"] in covered.get(chunk_key(c), ())]
    if len(gold) <= TOP_K:
        return gold
    q = embedder.embed_query(item["question"])
    vecs = embedder.embed_documents([c.page_content for c in gold])
    ranked = sorted(zip(gold, vecs), key=lambda cv: -sum(x * y for x, y in zip(q, cv[1])))
    return [c for c, _ in ranked[:TOP_K]]

class Timer:
    """Elapsed milliseconds without pacing and retry waits."""

    def __init__(self, pacer):
        self.pacer, self.start, self.waited = pacer, time.perf_counter(), pacer.waited

    def ms(self):
        return max(0.0, (time.perf_counter() - self.start - (self.pacer.waited - self.waited)) * 1000)


def generate(item, config, env):
    """Run one question and return the answer, context and timings."""
    timer = Timer(env["pacer"])
    confidence, fallback = None, False
    if config == "oracle":
        docs = oracle_context(item, env["chunks"], env["covered"], env["embedder"])
        timer = Timer(env["pacer"])
        answer = answer_from_context(env["llm"], item["question"], docs)
    else:
        confidence = score_retrieval_confidence(env["store"], item["question"])
        fallback = confidence < env["threshold"]
        if fallback:
            answer, docs = build_fallback_response(item["question"], confidence)["answer"], []
        else:
            session = new_session_id()
            try:
                result = ask(env["chains"][config], item["question"], session_id=session)
            finally:
                drop_session(session)
            answer, docs = result["answer"], result["source_documents"]
    return answer, docs, confidence, fallback, timer.ms()


def _citations(flags, is_gold):
    return {"cited": sum(flags), "cited_gold": sum(1 for f, g in zip(flags, is_gold) if f and g)}


def score_row(row):
    """Fill in refusal, correctness, grounding and citation fields from the
    saved answer and context."""
    answer, fallback = row["answer"], row["fallback"]
    texts = [c["text"] for c in row["context"]]
    is_gold = [row["gold"] in c["source"] for c in row["context"]]
    refused = fallback or scorers.is_refusal(answer)
    row.pop("claims", None)
    row.update(refused=refused, correct=None, correctness=None, grounding=None, grounded=None, citations=None)

    if row["answerable"]:
        if refused:
            row["correct"] = False
            row["correctness"] = {"token_f1": 0.0, "token_recall": 0.0}
        else:
            scores = scorers.correctness_scores(row["question"], row["reference"], answer)
            row["correctness"] = {k: round(v, 4) for k, v in scores.items()}
            row["correct"] = scorers.is_correct(scores)

    if not refused and texts:
        attributed = scorers.attribute(answer, texts)
        row["claims"] = [{"claim": c, "support": round(s, 4), "chunk": j} for c, s, j in attributed]
        row["grounding"] = round(scorers.grounding_score(attributed), 4)
        row["grounded"] = scorers.is_grounded(row["grounding"])
        if row["config"] != "oracle" and row["answerable"]:
            cited = set(scorers.cited_chunks(attributed))
            row["citations"] = _citations([j in cited for j in range(len(texts))], is_gold)
    return row


def evaluate(item, config, env):
    pacer = env["pacer"]
    pacer.reset_item()
    waited = pacer.waited
    answer, docs, confidence, fallback, answer_ms = generate(item, config, env)
    context = [{"source": sorted(env["covered"].get(chunk_key(d), ())), "text": d.page_content} for d in docs]
    is_gold = [item["gold"] in c["source"] for c in context]
    row = score_row({
        **item, "config": config, "backend": env["backend"], "model": env["model"], "answer": answer,
        "confidence": confidence, "fallback": fallback,
        "output_tokens": pacer.output_tokens, "truncated": pacer.truncated,
        "answer_ms": round(answer_ms, 1), "app_citation_ms": None, "context": context,
        "retrieved_gold": any(is_gold) if item["answerable"] else None, "app_citations": None,
    })

    if row["citations"] and config == "hybrid" and env.get("app_citations_left", 0) > 0:
        timer = Timer(pacer)
        checked = verify_sources(answer, docs, llm=env["cite_llm"])
        if pacer.error is not None:
            # verify_sources swallows errors, which would look like missing citations.
            raise pacer.error
        row["app_citation_ms"] = round(timer.ms(), 1)
        keys = {chunk_key(d) for d in checked["verified_sources"]}
        row["app_citations"] = _citations([chunk_key(d) in keys for d in docs], is_gold)
        env["app_citations_left"] -= 1

    row.update(model_calls=pacer.calls, input_tokens=pacer.input_tokens, total_output_tokens=pacer.output_tokens,
               retries=pacer.retries, waited_s=round(pacer.waited - waited, 2))
    return row


def _pooled(rows, num, den):
    pairs = [r for r in rows if r[den]]
    total = sum(r[den] for r in pairs)
    if not total:
        return {"value": None, "hits": 0, "n": 0, "ci95": None}
    ci = bootstrap_ci(pairs, lambda xs: sum(x[num] for x in xs) / sum(x[den] for x in xs))
    hits = sum(r[num] for r in pairs)
    return {"value": round(hits / total, 4), "hits": hits, "n": total, "ci95": [round(c, 4) for c in ci]}


def summarize(rows):
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if r["grounded"] is not None]
    precision, recall = precision_recall([r["refused"] for r in rows], [not r["answerable"] for r in rows])
    timed = [r["answer_ms"] for r in rows if not r["fallback"]]
    full = [r["answer_ms"] + r["app_citation_ms"] for r in rows if r["app_citation_ms"] is not None]

    out = {
        "n": len(rows),
        "correct": rate(sum(r["correct"] for r in ans), len(ans)),
        "token_f1": mean_ci([r["correctness"]["token_f1"] for r in ans]),
        "token_recall": mean_ci([r["correctness"]["token_recall"] for r in ans]),
        "grounded": rate(sum(r["grounded"] for r in answered), len(answered)),
        "retrieved_gold": rate(sum(r["retrieved_gold"] for r in ans), len(ans)),
        "false_refusal": rate(sum(r["refused"] for r in ans), len(ans)),
        "truncated": rate(sum(r["truncated"] for r in rows if not r["fallback"]), len(timed)),
        "latency_ms": {
            "n": len(timed), "p50": percentile(timed, 0.5), "p95": percentile(timed, 0.95),
            "with_citations_n": len(full),
            "with_citations_p50": percentile(full, 0.5), "with_citations_p95": percentile(full, 0.95),
        },
    }
    if unans:
        out["refusal_recall"] = recall
        out["refusal_precision"] = precision
        out["gate_recall"] = rate(sum(r["fallback"] for r in unans), len(unans))
        out["gate_false_refusal"] = rate(sum(r["fallback"] for r in ans), len(ans))
    for field, prefix in (("citations", "citation"), ("app_citations", "app_citation")):
        cites = [r[field] for r in ans if r[field]]
        if cites:
            out[f"{prefix}_hit"] = rate(sum(1 for c in cites if c["cited_gold"]), len(cites))
            out[f"{prefix}_precision"] = _pooled(cites, "cited_gold", "cited")
            out[f"{prefix}_none"] = rate(sum(1 for c in cites if not c["cited"]), len(cites))
    return out


def compare(base, other):
    a = {r["id"]: r for r in base if r["answerable"]}
    b = {r["id"]: r for r in other if r["answerable"]}
    ids = sorted(set(a) & set(b))
    out = {}
    if not ids:
        return out
    for name, get in (("correct", lambda r: float(r["correct"])), ("token_f1", lambda r: r["correctness"]["token_f1"])):
        x, y = [get(a[i]) for i in ids], [get(b[i]) for i in ids]
        lo, hi = paired_bootstrap(x, y)
        out[name] = {"delta": round((sum(y) - sum(x)) / len(ids), 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(ids)}
    return out


LABELS = [
    ("correct", "Correct (answerable questions)"),
    ("token_f1", "Token F1"),
    ("token_recall", "Token recall"),
    ("grounded", "Grounded (answered questions)"),
    ("citation_hit", "Citation hit (a cited chunk is from the gold source)"),
    ("citation_precision", "Citation precision"),
    ("citation_none", "No chunk cited"),
    ("app_citation_hit", "App citation check: hit"),
    ("app_citation_precision", "App citation check: precision"),
    ("app_citation_none", "App citation check: no chunk cited"),
    ("retrieved_gold", "Gold source in retrieved context"),
    ("refusal_recall", "Refusal recall"),
    ("refusal_precision", "Refusal precision"),
    ("false_refusal", "False refusals"),
    ("gate_recall", "Gate only: refusal recall"),
    ("gate_false_refusal", "Gate only: false refusals"),
    ("truncated", "Answers cut at the token limit"),
]


def fmt(m):
    if not m or m["value"] is None:
        return "n/a"
    count = f" ({m['hits']}/{m['n']})" if "hits" in m else f" (n={m['n']})"
    return f"{m['value']:.3f}{count} [{m['ci95'][0]:.2f}, {m['ci95'][1]:.2f}]"


def _secs(ms):
    return "n/a" if ms is None else f"{ms / 1000:.2f} s"


def render(report):
    meta, summary, usage = report["meta"], report["summary"], report["usage"]
    configs = list(summary)
    hw, sc = meta["hardware"], meta["scorers"]
    lines = [
        f"# End-to-end eval: {meta['dataset']} with {meta['model']}",
        "",
        f"Generator: **{meta['model']}** ({meta['backend']} backend). These numbers describe this model only.",
        "",
        f"- Command: `{meta['command']}`",
        *([f"- Scores recomputed from the saved answers with `{meta['rescored']['command']}`"] if "rescored" in meta else []),
        f"- Items done: {usage['items']}/{meta['total_items']}" + ("" if usage["complete"] else " (incomplete run)"),
        f"- Questions: {meta['n_answerable']} answerable, {meta['n_unanswerable']} unanswerable",
        f"- Corpus: {meta['corpus']['corpus']}, {meta['corpus']['docs']} docs, {meta['corpus']['chunks']} chunks. "
        f"Gold source unit: {meta['corpus']['gold_unit']}.",
        f"- Correctness scorer: {sc['correctness']}. Grounding scorer: {sc['grounding']}.",
        f"- Citations: {sc['citations']}.",
        f"- Gate threshold {meta['threshold']}. Hardware: {hw['cpu']}, {hw['logical_cpus']} logical CPUs.",
        f"- Model calls: {usage['model_calls']} ({usage['input_tokens']} input and {usage['output_tokens']} "
        f"output tokens, {usage['retries']} retries, {usage['waited_s']:.0f} s spent pacing or retrying).",
        "",
        "Brackets are 95% intervals.",
        "",
        "| Metric | " + " | ".join(configs) + " |",
        "|---|" + "---|" * len(configs),
    ]
    for key, label in LABELS:
        if any(key in summary[c] for c in configs):
            lines.append(f"| {label} | " + " | ".join(fmt(summary[c].get(key)) for c in configs) + " |")
    latency = [("p50", "Latency p50"), ("p95", "Latency p95")]
    if any(summary[c]["latency_ms"]["with_citations_n"] for c in configs):
        latency += [("with_citations_p50", "Latency p50 with app citation check"),
                    ("with_citations_p95", "Latency p95 with app citation check")]
    for key, label in latency:
        lines.append(f"| {label} | " + " | ".join(_secs(summary[c]["latency_ms"][key]) for c in configs) + " |")
    lines += ["", "Latency covers the gate, retrieval and generation. It excludes questions stopped by the gate, "
              "scoring, and rate limit waits. Oracle latency is generation only."]

    if report["comparisons"]:
        lines += ["", "Paired differences on answerable questions:", ""]
        for name, comp in report["comparisons"].items():
            for metric, c in comp.items():
                lines.append(f"- {name} {metric}: {c['delta']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] (n={c['n']})")

    if len(report["by_category"]) > 2:
        lines += ["", "| Category (hybrid) | n | Correct | Refused |", "|---|---|---|---|"]
        for cat, c in report["by_category"].items():
            correct = "n/a" if c["correct"] is None else f"{c['correct']}/{c['n']}"
            lines.append(f"| {cat} | {c['n']} | {correct} | {c['refused']}/{c['n']} |")
    return "\n".join(lines) + "\n"


def _write(path, text):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def load_meta(run_dir):
    with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def load_rows(run_dir):
    """Finished items. A half-written last line from a killed run is ignored."""
    path = os.path.join(run_dir, "items.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]
    rows = []
    for n, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if n < len(lines) - 1:
                raise
    return rows


def build_report(run_dir):
    meta = load_meta(run_dir)
    rows = load_rows(run_dir)
    groups = {c: [r for r in rows if r["config"] == c] for c in meta["configs"]}
    groups = {c: g for c, g in groups.items() if g}
    comparisons = {}
    if "hybrid" in groups:
        if "dense" in groups:
            comparisons["hybrid_vs_dense"] = compare(groups["dense"], groups["hybrid"])
        if "oracle" in groups:
            comparisons["oracle_vs_hybrid"] = compare(groups["hybrid"], groups["oracle"])
    by_category = {}
    for r in groups.get("hybrid", []):
        c = by_category.setdefault(r["category"], {"n": 0, "correct": 0 if r["answerable"] else None, "refused": 0})
        c["n"] += 1
        c["refused"] += r["refused"]
        if r["answerable"]:
            c["correct"] += r["correct"]
    usage = {
        "items": len(rows), "complete": len(rows) >= meta["total_items"],
        "model_calls": sum(r["model_calls"] for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["total_output_tokens"] for r in rows),
        "retries": sum(r["retries"] for r in rows),
        "waited_s": round(sum(r["waited_s"] for r in rows), 1),
    }
    report = {"meta": meta, "usage": usage, "summary": {c: summarize(g) for c, g in groups.items()},
              "comparisons": comparisons, "by_category": by_category}
    _write(os.path.join(run_dir, "report.json"), json.dumps(report, indent=2))
    text = render(report)
    _write(os.path.join(run_dir, "report.md"), text)
    print(text)
    return report


def save_rows(run_dir, rows):
    _write(os.path.join(run_dir, "items.jsonl"), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def rescore(run_dir):
    """Recompute local scores for saved answers without calling the generator."""
    meta = load_meta(run_dir)
    rows = load_rows(run_dir)
    for n, row in enumerate(rows, 1):
        score_row(row)
        print(f"[{n}/{len(rows)}] rescored", flush=True)
    meta["scorers"] = scorers.describe()
    meta["settings"]["scorers"] = scorers.load_config()
    meta["rescored"] = {"command": f"python eval/run_eval.py --rescore {run_dir.rstrip('/')}",
                        "at": datetime.now().isoformat(timespec="seconds"), "git_sha": git_sha()}
    save_rows(run_dir, rows)
    _write(os.path.join(run_dir, "meta.json"), json.dumps(meta, indent=2))
    return build_report(run_dir)


def model_dir(backend, model):
    slug = re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-")
    return os.path.join(RESULTS_DIR, f"{backend}_{slug}")


def find_unfinished(parent, settings):
    for run_dir in sorted(glob.glob(os.path.join(parent, f"{settings['dataset']}_*")), reverse=True):
        if not os.path.exists(os.path.join(run_dir, "meta.json")):
            continue
        meta = load_meta(run_dir)
        if meta.get("settings") == settings and len(load_rows(run_dir)) < meta["total_items"]:
            return run_dir
    return None


def new_run_dir(parent, dataset):
    base = os.path.join(parent, f"{dataset}_{datetime.now():%Y%m%d_%H%M%S}")
    run_dir, n = base, 1
    while os.path.exists(run_dir):
        n += 1
        run_dir = f"{base}_{n}"
    os.makedirs(run_dir)
    return run_dir


def make_pacer(backend, rpm=None, tpm=None):
    if backend != "groq":
        return Pacer()
    return Pacer(rpm=FREE_RPM if rpm is None else rpm, tpm=FREE_TPM if tpm is None else tpm)


def parse_args(argv):
    p = argparse.ArgumentParser(prog="eval/run_eval.py")
    p.add_argument("--backend", choices=["local", "groq"], default=None, help="default: LLM_BACKEND, else groq")
    p.add_argument("--model", default=None, help="Groq model, default: LLM_MODEL or openai/gpt-oss-120b")
    p.add_argument("--dataset", choices=["golden", "techqa"], default="golden")
    p.add_argument("--configs", default=None, help="comma list of hybrid,dense,oracle")
    p.add_argument("--answerable", type=int, default=30, help="TechQA answerable questions")
    p.add_argument("--unanswerable", type=int, default=20, help="TechQA unanswerable questions")
    p.add_argument("--distractors", type=int, default=270, help="TechQA extra documents")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--threshold", type=float, default=CONFIDENCE_THRESHOLD)
    p.add_argument("--app-citations", type=int, default=0, metavar="N",
                   help="also run the app's citation check on the first N answered hybrid items (up to 15 calls each)")
    p.add_argument("--rpm", type=int, default=None, help=f"Groq requests per minute (default {FREE_RPM}, 0 is off)")
    p.add_argument("--tpm", type=int, default=None, help=f"Groq tokens per minute (default {FREE_TPM}, 0 is off)")
    p.add_argument("--fresh", action="store_true", help="start a new run even if an unfinished one exists")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue this run")
    p.add_argument("--report", metavar="RUN_DIR", help="rebuild the report for a run")
    p.add_argument("--rescore", metavar="RUN_DIR", help="recompute scores for a run's saved answers")
    p.add_argument("--dry-run", action="store_true", help="print the maximum number of model calls and exit")
    args = p.parse_args(argv)
    if args.resume:
        if not os.path.exists(os.path.join(args.resume, "meta.json")):
            sys.exit(f"No run found in {args.resume}")
        # Flags left out take the values of the run being resumed.
        old = dict(load_meta(args.resume).get("settings", {}))
        old.pop("scorers", None)
        old["configs"] = ",".join(old.get("configs", [])) or None
        if old.get("backend") == "local" or args.backend == "local":
            old.pop("model", None)
        p.set_defaults(**old)
        args = p.parse_args(argv)
    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)

    if args.report:
        build_report(args.report)
        return 0
    if args.rescore:
        rescore(args.rescore)
        return 0

    try:
        backend = backend_name(args.backend)
    except ValueError as e:
        sys.exit(str(e))
    if args.model and backend == "local":
        sys.exit("--model is for Groq. Set LOCAL_MODEL_PATH to use another local GGUF file.")
    model = args.model or model_name(backend)
    default = "hybrid" if args.dataset == "golden" else "hybrid,oracle"
    configs = (args.configs or default).split(",")
    if set(configs) - set(CONFIGS):
        sys.exit(f"--configs takes a comma list of {','.join(CONFIGS)}")

    settings = {"backend": backend, "model": model, "dataset": args.dataset, "configs": configs,
                "limit": args.limit, "threshold": args.threshold, "app_citations": args.app_citations,
                "scorers": scorers.load_config()}
    if args.dataset == "techqa":
        settings.update(answerable=args.answerable, unanswerable=args.unanswerable, distractors=args.distractors)

    parent = model_dir(backend, model)
    run_dir = args.resume
    if run_dir:
        if not os.path.exists(os.path.join(run_dir, "meta.json")):
            sys.exit(f"No run found in {run_dir}")
        old = load_meta(run_dir).get("settings", {})
        diff = sorted(k for k in set(old) | set(settings) if old.get(k) != settings.get(k))
        if diff:
            sys.exit(f"Cannot resume {run_dir}: {', '.join(diff)} differ. Use the original command or --fresh.")
    elif not args.fresh:
        run_dir = find_unfinished(parent, settings)

    if backend == "groq" and not args.dry_run and not os.getenv("GROQ_API_KEY"):
        sys.exit("GROQ_API_KEY is not set. Add it to .env, or pass --backend local.")

    docs = None
    if args.dataset == "golden":
        items = e2e_data.load_golden()
    else:
        items, docs = e2e_data.load_techqa_sample(args.answerable, args.unanswerable, args.distractors)
    items = items[: args.limit] if args.limit else items
    plan = [(item, c) for item in items for c in configs if c != "oracle" or item["answerable"]]
    rows = load_rows(run_dir) if run_dir else []
    done = {(r["id"], r["config"]) for r in rows}
    todo = [(item, c) for item, c in plan if (item["id"], c) not in done]
    left = max(0, args.app_citations - sum(1 for r in rows if r["app_citations"]))
    if "hybrid" not in configs:
        left = 0
    budget = len(todo) + min(left, sum(1 for i, c in todo if c == "hybrid" and i["answerable"])) * MAX_APP_CITATION_CALLS
    print(f"{model} ({backend}) on {args.dataset}: {len(done)}/{len(plan)} items done, "
          f"at most {budget} model calls to go.", flush=True)
    if args.dry_run:
        return 0
    if run_dir and not todo:
        build_report(run_dir)
        return 0

    from src.vectorstore import get_embedder

    pacer = make_pacer(backend, args.rpm, args.tpm)
    inner = get_chat_model(backend, model=model, **(GROQ_OPTIONS if backend == "groq" else {}))
    llm = PacedChat(inner=inner, pacer=pacer)
    if backend == "local":
        inner.invoke("Say ok.")
    # Load the scorers before spending any model calls.
    scorers.warm_up()

    store, chunks, covered, corpus = e2e_data.build_golden() if docs is None else e2e_data.build_techqa(docs)
    env = {
        "store": store, "chunks": chunks, "covered": covered, "embedder": get_embedder(),
        "llm": llm, "pacer": pacer, "backend": backend, "model": model, "threshold": args.threshold,
        "app_citations_left": left, "chains": {},
        "cite_llm": PacedChat(inner=inner, pacer=pacer, max_tokens=8 if backend == "local" else None),
    }
    if "hybrid" in configs:
        retriever = HybridRetriever(vectorstore=store, bm25_index=build_bm25_index(chunks), chunks=chunks)
        env["chains"]["hybrid"] = build_rag_chain(store, chunks, llm=llm, retriever=retriever)
    if "dense" in configs:
        env["chains"]["dense"] = build_rag_chain(store, chunks, llm=llm, retriever=DenseRetriever(vectorstore=store))

    if run_dir:
        print(f"Resuming {run_dir}")
    else:
        run_dir = new_run_dir(parent, args.dataset)
        meta = {
            "started": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(["python eval/run_eval.py", *argv]),
            "dataset": args.dataset, "backend": backend, "model": model,
            "max_tokens": LOCAL_MAX_TOKENS if backend == "local" else None,
            "pacing": {"rpm": pacer.rpm, "tpm": pacer.tpm},
            "configs": configs, "threshold": args.threshold, "seed": e2e_data.SEED,
            "total_items": len(plan),
            "n_answerable": sum(i["answerable"] for i in items),
            "n_unanswerable": sum(not i["answerable"] for i in items),
            "corpus": corpus, "scorers": scorers.describe(), "hardware": hardware(), "git_sha": git_sha(),
            "settings": settings,
        }
        _write(os.path.join(run_dir, "meta.json"), json.dumps(meta, indent=2))

    path = os.path.join(run_dir, "items.jsonl")
    save_rows(run_dir, rows)
    status = 0
    with open(path, "a", encoding="utf-8") as out:
        for n, (item, config) in enumerate(todo, len(done) + 1):
            try:
                row = evaluate(item, config, env)
            except StopRun as e:
                print(f"\nStopped: {e}\n{n - 1}/{len(plan)} items saved. Rerun the same command later to resume.")
                status = 2
                break
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            os.fsync(out.fileno())
            print(f"[{n}/{len(plan)}] {config} refused={row['refused']} correct={row['correct']} "
                  f"grounded={row['grounded']} {row['answer_ms']:.0f}ms", flush=True)
    build_report(run_dir)
    print(f"Saved: {os.path.relpath(run_dir, ROOT)}")
    return status


if __name__ == "__main__":
    sys.exit(main())
