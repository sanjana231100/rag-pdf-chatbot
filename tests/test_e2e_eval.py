import json

import httpx
import langchain_groq

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import HumanMessage, SystemMessage

from eval import e2e_data, e2e_eval, metrics, pacing, regression_gate, scorers, validate_scorers
from src import llm, rag_chain, vectorstore


class FakeLlama:
    def __init__(self, reply="Twenty days of paid leave are given each year."):
        self.reply = reply
        self.calls = []

    def create_chat_completion(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        text = messages[-1]["content"]
        reply = "yes" if "Does the source passage" in text else self.reply
        return {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def test_backend_defaults_to_groq(monkeypatch):
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert llm.backend_name() == "groq"
    assert llm.model_name() == llm.GROQ_MODEL
    with pytest.raises(ValueError):
        llm.backend_name("other")


def test_local_backend_is_used_by_the_chain(monkeypatch):
    fake = FakeLlama()
    monkeypatch.setenv("LLM_BACKEND", "local")
    monkeypatch.setattr(llm, "load_local_model", lambda: fake)
    docs = [Document(page_content=f"leave rule {i}") for i in range(4)]

    class Store:
        def similarity_search(self, query, k=4):
            return docs

    chain = rag_chain.build_rag_chain(Store(), docs)
    result = rag_chain.ask(chain, "leave?", session_id="local-test")
    rag_chain.drop_session("local-test")
    assert result["answer"] == fake.reply
    messages, kwargs = fake.calls[0]
    assert [m["role"] for m in messages] == ["system", "user"]
    assert kwargs["temperature"] == 0.0


def test_local_chat_reports_usage():
    out = llm.LocalChat(model=FakeLlama()).invoke([SystemMessage("s"), HumanMessage("q")])
    assert out.usage_metadata["output_tokens"] == 5


def test_intervals_and_agreement():
    lo, hi = metrics.wilson_ci(0, 10)
    assert lo == 0 and 0.25 < hi < 0.3
    assert metrics.rate(0, 0)["value"] is None
    assert metrics.mean_ci([0.5, 0.5])["ci95"] == [0.5, 0.5]
    assert metrics.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1
    assert metrics.auroc([0.9, 0.1], [True, False]) == 1
    assert metrics.auroc([0.5, 0.5], [True, False]) == 0.5
    t = metrics.best_threshold([0.2, 0.3, 0.8, 0.9], [False, False, True, True])
    assert 0.3 < t < 0.8
    p, r = metrics.precision_recall([True, True, False], [True, False, True])
    assert p["value"] == 0.5 and r["value"] == 0.5


def test_token_overlap_keeps_decimals():
    assert "1.5" in metrics.content_tokens("paid at 1.5 times")
    p, r, f1 = metrics.token_overlap("You get 20 days of leave every year", "20 days")
    assert r == 1 and p < 1 and p < f1 < r
    assert metrics.token_overlap("", "20 days") == (0.0, 0.0, 0.0)


def test_refusals_and_claims():
    assert scorers.is_refusal("I could not find that information in the document.")
    assert scorers.is_refusal("I couldn’t find that.")
    assert scorers.is_refusal("Unable to answer based on given passages.")
    assert not scorers.is_refusal("Employees get 20 days of leave.")
    assert not scorers.is_refusal("The installer is unable to find the required class.")
    claims = scorers.split_claims("Steps:\n1. Open the settings page.\n- Restart the server now.")
    assert claims == ["Open the settings page.", "Restart the server now."]


def test_attribute_picks_best_chunk(monkeypatch):
    monkeypatch.setattr(scorers, "support_prob", lambda pairs: [0.9 if "twenty" in p else 0.1 for p, _ in pairs])
    chunks = ["Parking is free.", "Annual leave is twenty days."]
    out = scorers.attribute("Annual leave is twenty days.", chunks)
    assert out == [("Annual leave is twenty days.", 0.9, 1)]
    assert scorers.cited_chunks(out) == [1]


def test_every_golden_section_maps_to_a_chunk():
    from src.ingest import load_and_split_pdf

    gold = {i["gold"] for i in e2e_data.load_golden() if i["gold"]}
    covered = e2e_data.section_map(load_and_split_pdf(e2e_data.HANDBOOK, table_aware=False), gold)
    assert set().union(*covered.values()) == gold


def test_techqa_sample_is_seeded(tmp_path):
    rows = []
    for i in range(12):
        (tmp_path / f"d{i}.txt").write_text(f"document {i} text")
        rows.append({"id": f"q{i:02}", "question": "q", "answer": "a", "is_impossible": i >= 6,
                     "contexts": [] if i >= 6 else [{"filename": f"d{i}.txt", "text": "t"}]})
    (tmp_path / "train.json").write_text(json.dumps(rows))
    items, docs = e2e_data.load_techqa_sample(3, 2, 4, cache_dir=str(tmp_path))
    assert (items, docs) == e2e_data.load_techqa_sample(3, 2, 4, cache_dir=str(tmp_path))
    assert sum(not i["answerable"] for i in items) == 2
    assert len(docs) == 7 and all(i["gold"] in docs for i in items if i["answerable"])


def test_gate_ignores_noise_and_catches_drops():
    base = {str(i): {"m": 0.8} for i in range(100)}
    noise = {q: {"m": 0.79 if int(q) % 2 else 0.8} for q in base}
    drop = {q: {"m": 0.6} for q in base}
    assert not regression_gate.compare(base, noise)["m"]["failed"]
    assert regression_gate.compare(base, drop)["m"]["failed"]
    with pytest.raises(ValueError):
        regression_gate.compare(base, {})


def test_balanced_sample():
    items = [{"id": str(i), "label": i < 3} for i in range(20)]
    sample = validate_scorers.balanced_sample(items, 6)
    assert sum(i["label"] for i in sample) == 3 and len(sample) == 6


ANSWER = "Twenty days of paid leave are given each year."
GOOD = {"id": "1", "question": "leave?", "reference": "twenty days of paid leave", "category": "answerable",
        "answerable": True, "gold": "a"}
BAD = {"id": "2", "question": "unknown", "reference": None, "category": "unanswerable",
       "answerable": False, "gold": None}


@pytest.fixture
def corpus(monkeypatch, tmp_path):
    embedder = DeterministicFakeEmbedding(size=8)
    monkeypatch.setattr(vectorstore, "get_embedder", lambda: embedder)
    monkeypatch.setattr(scorers, "entailment", lambda pairs: [0.99] * len(pairs))
    monkeypatch.setattr(scorers, "support_prob", lambda pairs: [0.99 if "leave" in p else 0.01 for p, _ in pairs])
    monkeypatch.setattr(scorers, "warm_up", lambda: None)
    monkeypatch.setattr(e2e_eval, "score_retrieval_confidence", lambda _s, q: 0.0 if q == "unknown" else 0.9)
    monkeypatch.setattr(e2e_eval, "RESULTS_DIR", str(tmp_path / "e2e"))
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_MODEL_PATH", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-used")
    chunks = e2e_data.chunk_docs({"a": ANSWER, "b": "Parking is free.", "c": "Lunch is served at noon."})
    store = vectorstore.build_vectorstore(chunks)
    covered = {e2e_eval.chunk_key(c): {c.metadata["source"]} for c in chunks}
    info = {"corpus": "c", "docs": 3, "chunks": 3, "gold_unit": "doc"}
    items = [GOOD, BAD, {**GOOD, "id": "3"}, {**GOOD, "id": "4"}]
    monkeypatch.setattr(e2e_data, "load_golden", lambda: items)
    monkeypatch.setattr(e2e_data, "build_golden", lambda: (store, chunks, covered, info))
    monkeypatch.setattr(e2e_data, "load_techqa_sample", lambda *a: (items, {"a": ANSWER}))
    monkeypatch.setattr(e2e_data, "build_techqa", lambda docs: (store, chunks, covered, info))
    return {"store": store, "chunks": chunks, "covered": covered, "embedder": embedder, "root": tmp_path / "e2e"}


class FakeGroq:
    """Stands in for the Groq HTTP API behind the real client."""

    def __init__(self):
        self.requests, self.script, self.now, self.sleeps = [], [], 0.0, []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def handle(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if self.script:
            failure = self.script.pop(0)
            if failure:
                status, headers, message = failure
                return httpx.Response(status, headers=headers, json={"error": {"message": message}})
        text = "YES" if "Does the source passage" in body["messages"][-1]["content"] else ANSWER
        return httpx.Response(200, json={
            "id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})


@pytest.fixture
def groq(monkeypatch, corpus):
    fake, real = FakeGroq(), langchain_groq.ChatGroq

    def client(**kwargs):
        assert kwargs["max_retries"] == 0
        return real(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(fake.handle)))

    monkeypatch.setattr(langchain_groq, "ChatGroq", client)
    monkeypatch.setattr(pacing.time, "perf_counter", lambda: fake.now)
    make = e2e_eval.make_pacer

    def make_pacer(*args):
        pacer = make(*args)
        pacer.clock, pacer.sleep = (lambda: fake.now), fake.sleep
        return pacer

    monkeypatch.setattr(e2e_eval, "make_pacer", make_pacer)
    return fake


def runs(corpus):
    return sorted(str(p.parent) for p in corpus["root"].glob("*/*/meta.json"))


def report(run_dir):
    with open(f"{run_dir}/report.json") as f:
        return json.load(f)


def test_local_run_and_report(monkeypatch, corpus):
    fake = FakeLlama()
    monkeypatch.setattr(llm, "load_local_model", lambda: fake)
    assert e2e_eval.main(["--backend", "local", "--dataset", "techqa", "--app-citations", "1"]) == 0
    (run_dir,) = runs(corpus)
    rows = e2e_eval.load_rows(run_dir)
    assert len(rows) == 7
    assert rows[0]["output_tokens"] == 5 and rows[0]["citations"] == {"cited": 1, "cited_gold": 1}
    assert rows[0]["app_citations"] == {"cited": 3, "cited_gold": 1} and rows[0]["model_calls"] == 4
    assert rows[2]["fallback"] and rows[2]["grounded"] is None and rows[2]["model_calls"] == 0
    assert rows[3]["app_citations"] is None
    r = report(run_dir)
    s = r["summary"]["hybrid"]
    assert s["refusal_recall"]["value"] == 1 and s["citation_hit"]["value"] == 1
    assert s["app_citation_precision"]["n"] == 3
    assert r["usage"]["complete"] and r["usage"]["model_calls"] == 9
    with open(f"{run_dir}/report.md") as f:
        assert llm.LOCAL_MODEL in f.read()
    calls = len(fake.calls)
    assert e2e_eval.main(["--rescore", run_dir]) == 0
    assert len(fake.calls) == calls and e2e_eval.load_rows(run_dir) == rows


def test_groq_run_makes_one_call_per_item(groq, corpus):
    assert e2e_eval.main(["--backend", "groq", "--dataset", "techqa"]) == 0
    assert len(groq.requests) == 6
    assert {r["model"] for r in groq.requests} == {llm.GROQ_MODEL}
    (run_dir,) = runs(corpus)
    assert "groq_openai-gpt-oss-120b" in run_dir
    r = report(run_dir)
    assert r["meta"]["pacing"] == {"rpm": pacing.FREE_RPM, "tpm": pacing.FREE_TPM}
    assert r["usage"]["model_calls"] == 6 and r["usage"]["input_tokens"] == 600
    assert all(row["model"] == llm.GROQ_MODEL for row in e2e_eval.load_rows(run_dir))


def test_backend_from_env_and_flag_override(monkeypatch, groq, corpus):
    monkeypatch.setattr(llm, "load_local_model", lambda: FakeLlama())
    monkeypatch.setenv("LLM_BACKEND", "local")
    e2e_eval.main(["--dataset", "golden", "--limit", "1"])
    assert not groq.requests
    e2e_eval.main(["--backend", "groq", "--dataset", "golden", "--limit", "1"])
    assert len(groq.requests) == 1
    monkeypatch.delenv("LLM_BACKEND")
    e2e_eval.main(["--dataset", "golden", "--limit", "1"])
    assert len(groq.requests) == 2


def test_groq_needs_a_key_except_for_dry_run(monkeypatch, corpus, capsys):
    monkeypatch.delenv("GROQ_API_KEY")
    assert e2e_eval.main(["--backend", "groq", "--dataset", "techqa", "--dry-run"]) == 0
    assert "at most 7 model calls" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="GROQ_API_KEY"):
        e2e_eval.main(["--backend", "groq"])
    assert not runs(corpus)


def test_short_429_and_pacing_stay_out_of_latency(groq, corpus):
    groq.script = [(429, {"retry-after": "7"}, "Rate limit reached"), (503, {}, "overloaded")]
    assert e2e_eval.main(["--backend", "groq", "--rpm", "1"]) == 0
    rows = e2e_eval.load_rows(runs(corpus)[0])
    assert groq.sleeps[:2] == [8.0, 11.0] and groq.sleeps[2] > 59
    assert rows[0]["retries"] == 2 and rows[0]["waited_s"] == 19.0
    assert rows[2]["waited_s"] > 59
    assert all(r["answer_ms"] == 0 for r in rows)


def test_daily_limit_stops_and_resumes(groq, corpus):
    cmd = ["--backend", "groq", "--dataset", "golden"]
    groq.script = [None, (429, {}, "Rate limit reached on requests per day. Please try again in 14m24s.")]
    assert e2e_eval.main(cmd) == 2
    (run_dir,) = runs(corpus)
    assert [r["id"] for r in e2e_eval.load_rows(run_dir)] == ["1", "2"]
    assert not report(run_dir)["usage"]["complete"]

    with open(f"{run_dir}/items.jsonl", "a") as f:
        f.write('{"id": "3", "conf')
    groq.requests.clear()
    assert e2e_eval.main(cmd) == 0
    assert len(groq.requests) == 2 and runs(corpus) == [run_dir]
    assert [r["id"] for r in e2e_eval.load_rows(run_dir)] == ["1", "2", "3", "4"]
    assert report(run_dir)["usage"]["complete"]


def test_limit_during_app_citations_drops_the_item(groq, corpus):
    groq.script = [None, (429, {"retry-after": "3600"}, "Rate limit reached")]
    assert e2e_eval.main(["--backend", "groq", "--app-citations", "1"]) == 2
    assert e2e_eval.load_rows(runs(corpus)[0]) == []


def test_runs_for_different_models_stay_separate(groq, corpus):
    groq.script = [None, (429, {"retry-after": "3600"}, "Rate limit reached")]
    e2e_eval.main(["--backend", "groq"])
    (first,) = runs(corpus)
    other = ["--backend", "groq", "--model", "openai/gpt-oss-20b"]
    with pytest.raises(SystemExit, match="model"):
        e2e_eval.main([*other, "--resume", first])
    groq.requests.clear()
    assert e2e_eval.main(other) == 0
    assert len(groq.requests) == 3 and len(runs(corpus)) == 2
    assert len(e2e_eval.load_rows(first)) == 2


def test_pacer_token_window_and_durations():
    fake = FakeGroq()
    pacer = pacing.Pacer(tpm=1000, clock=lambda: fake.now, sleep=fake.sleep)
    pacer.recent.append((0.0, 800))
    pacer.acquire(100)
    assert not fake.sleeps
    pacer.acquire(300)
    assert fake.now >= 60 and pacer.waited == fake.now
    assert pacing.parse_duration("1m2.5s") == 62.5 and pacing.parse_duration("250ms") == 0.25


def test_pacer_spaces_requests_after_initial_burst():
    fake = FakeGroq()
    pacer = pacing.Pacer(rpm=10, clock=lambda: fake.now, sleep=fake.sleep)
    for _ in range(10):
        pacer.acquire(100)
    assert not fake.sleeps
    pacer.acquire(100)
    assert fake.now == 6.0
    fake.now += 54.0
    for _ in range(9):
        pacer.acquire(100)
    assert fake.now == 60.0
    pacer.acquire(100)
    assert fake.now == 66.0
