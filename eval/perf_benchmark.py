"""
Per-stage timing and concurrency load test for the API.

    python eval/perf_benchmark.py --model stub --label after
    python eval/perf_benchmark.py --model local --questions 8 --levels "" --label after
    python eval/perf_benchmark.py --repo ../older-checkout --label before

The API runs under uvicorn in this process with the real embedder, index and
retrieval. Its Groq client talks to a local HTTP server that either returns
canned replies after a fixed delay (--model stub) or runs the local CPU model
one call at a time (--model local). Every request starts a new knowledge base
conversation. --repo measures another checkout with the same harness.
"""

import argparse
import asyncio
import json
import logging
import os
import platform
import re
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eval.metrics import percentile

RESULTS_DIR = os.path.join(ROOT, "eval", "results")
STUB_ANSWER = ("Full-time employees receive twenty days of paid annual leave each year. "
               "Leave requests need approval from a direct manager. "
               "Unused leave can be carried forward up to a limit.")
STAGES = ("setup", "gate", "retrieval", "generation", "citations", "total")


def call_kind(prompt):
    if "Does the source passage" in prompt:
        return "pair"
    if "Claims:" in prompt and "Sources:" in prompt:
        return "batch"
    return "generation"


def _stub_supports(claim_no, source):
    return claim_no == 1 and "annual leave" in source.lower()


def stub_reply(kind, prompt):
    """Both check styles get the same verdicts: the first claim is supported
    by sources that mention annual leave."""
    if kind == "pair":
        first = STUB_ANSWER.split(". ")[0] in prompt.split("Source passage:")[0]
        return "YES" if first and _stub_supports(1, prompt.split("Source passage:")[1]) else "NO"
    if kind == "batch":
        sources, claims = prompt.split("Sources:\n", 1)[1].split("\n\nClaims:\n", 1)
        sources = re.split(r"(?:^|\n\n)\[\d+\] ", sources)[1:]
        keys = re.findall(r'"(\d+)"', claims.rsplit("exactly:", 1)[-1])
        return json.dumps({k: [i for i, s in enumerate(sources, 1) if _stub_supports(int(k), s)] for k in keys})
    return STUB_ANSWER


class ModelServer:
    """Minimal chat completions endpoint that records every call."""

    def __init__(self, mode, delay):
        self.mode, self.delay, self.calls = mode, delay, []
        self.lock = threading.Lock()
        self.llama = None
        if mode == "local":
            from src.llm import load_local_model
            self.llama = load_local_model()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                text = outer.complete(body["messages"])
                data = json.dumps({
                    "id": "bench", "object": "chat.completion", "created": 0, "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                }).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def complete(self, messages):
        start = time.perf_counter()
        prompt = messages[-1]["content"]
        kind = call_kind(prompt)
        if self.llama is None:
            time.sleep(self.delay)
            text = stub_reply(kind, prompt)
        else:
            with self.lock:
                out = self.llama.create_chat_completion(
                    messages=[{"role": m["role"], "content": m["content"]} for m in messages],
                    temperature=0.0, max_tokens=8 if kind == "pair" else 200)
            text = (out["choices"][0]["message"].get("content") or "").strip()
        self.calls.append((kind, (time.perf_counter() - start) * 1000))
        return text


def instrument(api, timings):
    """Time the gate and retrieval the same way in old and new checkouts."""
    from src import confidence, rag_chain

    def timed(name, fn):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                timings[name] = timings.get(name, 0.0) + (time.perf_counter() - start) * 1000
        return wrapper

    gate = timed("gate", confidence.score_retrieval_confidence)
    confidence.score_retrieval_confidence = gate
    if hasattr(api, "score_retrieval_confidence"):
        api.score_retrieval_confidence = gate
    rag_chain.hybrid_search = timed("retrieval", rag_chain.hybrid_search)


def serve(app):
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return f"http://127.0.0.1:{port}"


def stats(values):
    return {"n": len(values), "p50": round(percentile(values, 0.5), 1), "p95": round(percentile(values, 0.95), 1),
            "mean": round(sum(values) / len(values), 1)}


def measure_stages(url, questions, model, timings):
    import httpx

    rows = []
    with httpx.Client(base_url=url, timeout=600) as client:
        for q in questions:
            timings.clear()
            model.calls.clear()
            start = time.perf_counter()
            r = client.post("/v1/ask", json={"question": q, "mode": "kb"})
            total = (time.perf_counter() - start) * 1000
            r.raise_for_status()
            body = r.json()
            gen = sum(ms for k, ms in model.calls if k == "generation")
            cite = sum(ms for k, ms in model.calls if k != "generation")
            row = {"gate": timings.get("gate", 0.0), "retrieval": timings.get("retrieval", 0.0),
                   "generation": gen, "citations": cite, "total": total}
            row["setup"] = max(0.0, total - sum(v for k, v in row.items() if k != "total"))
            row = {k: round(v, 1) for k, v in row.items()}
            row.update(question=q, model_calls=len(model.calls), fallback=body["is_fallback"],
                       verified=len(body["verified_sources"]), citation_status=body.get("citation_status"))
            rows.append(row)
            print(f"  {total:8.0f} ms  {row['model_calls']:2} calls  {q[:60]}", flush=True)
    return rows


async def run_load(url, questions, level, n):
    import httpx

    queue = iter(range(n))
    latencies, errors = [], []

    async def worker(client):
        for i in queue:
            start = time.perf_counter()
            try:
                r = await client.post("/v1/ask", json={"question": questions[i % len(questions)], "mode": "kb"})
                ok = r.status_code == 200
            except httpx.HTTPError:
                ok = False
            (latencies if ok else errors).append((time.perf_counter() - start) * 1000)

    limits = httpx.Limits(max_connections=level)
    async with httpx.AsyncClient(base_url=url, timeout=600, limits=limits) as client:
        start = time.perf_counter()
        await asyncio.gather(*(worker(client) for _ in range(level)))
        elapsed = time.perf_counter() - start
    out = {"concurrency": level, "requests": n, "errors": len(errors), "seconds": round(elapsed, 2),
           "throughput_rps": round(len(latencies) / elapsed, 2)}
    if latencies:
        out["latency_ms"] = stats(latencies)
    return out


def render(report):
    lines = [f"# Request path benchmark: {report['label']}", "",
             f"- Command: `{report['command']}`",
             f"- Code measured: `{report['git_sha']}`",
             f"- Chat model: {report['model']}",
             f"- Hardware: {report['cpu']}, {report['logical_cpus']} logical CPUs",
             "- Workload: POST /v1/ask in knowledge base mode, a new conversation per request, after one warm-up request.",
             ""]
    s = report["stages"]
    lines += [f"## Stages ({s['total']['n']} sequential requests)", "", "| Stage | p50 ms | p95 ms |", "|---|---|---|"]
    lines += [f"| {k} | {s[k]['p50']:.1f} | {s[k]['p95']:.1f} |" for k in STAGES]
    c = report["model_calls"]
    lines += ["", f"Model calls per answer: mean {c['mean']:.2f}, min {c['min']}, max {c['max']}.",
              "Generation and citations are time spent in model calls. Setup is the remainder, "
              "mostly session setup and HTTP overhead."]
    if report["load"]:
        lines += ["", "## Load", "", "| Concurrency | Requests | Errors | Throughput (req/s) | p50 ms | p95 ms | Calls/request |",
                  "|---|---|---|---|---|---|---|"]
        for r in report["load"]:
            lat = r.get("latency_ms", {"p50": float("nan"), "p95": float("nan")})
            lines.append(f"| {r['concurrency']} | {r['requests']} | {r['errors']} | {r['throughput_rps']:.2f} | "
                         f"{lat['p50']:.0f} | {lat['p95']:.0f} | {r['calls_per_request']:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    argv = sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["stub", "local"], default="stub")
    p.add_argument("--delay-ms", type=float, default=100, help="fixed delay per stub call")
    p.add_argument("--questions", type=int, default=20)
    p.add_argument("--levels", default="1,4,8,16")
    p.add_argument("--requests", type=int, default=48, help="requests per concurrency level")
    p.add_argument("--repo", default=ROOT, help="checkout to measure")
    p.add_argument("--label", default="run")
    p.add_argument("--out", default=RESULTS_DIR)
    args = p.parse_args(argv)

    model = ModelServer(args.model, args.delay_ms / 1000)
    if args.model == "local":
        from src.llm import LOCAL_MODEL
        described = f"{LOCAL_MODEL} on CPU through llama.cpp, one call at a time"
        # Keep the timeouts out of the measurement.
        os.environ.update(LLM_TIMEOUT_S="600", REQUEST_TIMEOUT_S="600")
    else:
        described = (f"stub with a fixed {args.delay_ms:g} ms delay per call and a fixed three-sentence answer "
                     "(the same fixed citation verdicts for both check styles)")

    os.environ.update(LLM_BACKEND="groq", GROQ_API_KEY="benchmark", GROQ_API_BASE=model.url, USE_RERANKER="false")
    repo = os.path.abspath(args.repo)
    for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
        del sys.modules[name]
    sys.path.insert(0, repo)
    os.chdir(repo)

    from scripts.seed_knowledge_base import seed
    seed()
    import api.main as api
    assert os.path.abspath(api.__file__).startswith(repo + os.sep)
    logging.getLogger("rag.pipeline").setLevel(logging.WARNING)

    timings = {}
    instrument(api, timings)
    url = serve(api.app)

    with open(os.path.join(ROOT, "eval", "golden_qa.json")) as f:
        pool = [r["question"] for r in json.load(f) if r["difficulty"] in ("straightforward", "multi_hop")]
    step = max(1, len(pool) // args.questions)
    questions = pool[::step][:args.questions]

    measure_stages(url, questions[:1], model, timings)
    rows = measure_stages(url, questions, model, timings)
    calls = [r["model_calls"] for r in rows]

    load = []
    for level in [int(x) for x in args.levels.split(",") if x]:
        model.calls.clear()
        result = asyncio.run(run_load(url, questions, level, args.requests))
        result["calls_per_request"] = round(len(model.calls) / args.requests, 2)
        load.append(result)
        print(f"  {result}", flush=True)

    cpu = platform.processor() or platform.machine()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            cpu = next((line.split(":", 1)[1].strip() for line in f if line.startswith("model name")), cpu)

    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True).stdout.strip()

    sha = git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--", "src", "api") else "")
    report = {"label": args.label, "command": " ".join(["python eval/perf_benchmark.py",
                                                        *(a if a else '""' for a in argv)]),
              "git_sha": sha, "model": described, "cpu": cpu, "logical_cpus": os.cpu_count(),
              "stages": {k: stats([r[k] for r in rows]) for k in STAGES},
              "model_calls": {"mean": round(sum(calls) / len(calls), 2), "min": min(calls), "max": max(calls)},
              "load": load, "items": rows}
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"perf_{args.label}_{args.model}_{datetime.now():%Y%m%d_%H%M%S}")
    with open(base + ".json", "w") as f:
        json.dump(report, f, indent=1)
    text = render(report)
    with open(base + ".md", "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
