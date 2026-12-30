import json
from pathlib import Path

from eval.techqa_benchmark import load_techqa, ndcg_at, paired_bootstrap, recall_at
from eval.threshold_sweep import pick_threshold, score_threshold, split_questions
from scripts.download_techqa import download

ROOT = Path(__file__).resolve().parents[1]


def test_techqa_subset_keeps_gold_docs_and_is_deterministic(tmp_path):
    cache = tmp_path / "techqa"
    corpus = cache / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "gold_a.txt").write_text("gold document A about ETCH-07")
    (corpus / "gold_b.txt").write_text("gold document B about CVE-2017-3156")
    for i in range(8):
        (corpus / f"other_{i}.txt").write_text(f"distractor {i}")

    rows = [
        {
            "id": "Q1",
            "question": "What is ETCH-07?",
            "answer": "A",
            "is_impossible": False,
            "contexts": [{"filename": "gold_a.txt", "text": "gold document A"}],
        },
        {
            "id": "Q2",
            "question": "Unanswerable",
            "answer": "-",
            "is_impossible": True,
            "contexts": [],
        },
        {
            "id": "Q3",
            "question": "What is CVE-2017-3156?",
            "answer": "B",
            "is_impossible": False,
            "contexts": [{"filename": "gold_b.txt", "text": "gold document B"}],
        },
    ]
    (cache / "train.json").write_text(json.dumps(rows))

    docs, queries, qrels, meta = load_techqa(cache_dir=str(cache), subset_size=5, seed=7)
    docs_again, _, _, _ = load_techqa(cache_dir=str(cache), subset_size=5, seed=7)

    assert [qid for qid, _ in queries] == ["Q1", "Q3"]
    assert qrels["Q1"] == {"gold_a.txt"}
    assert meta["skipped_impossible"] == 1
    assert meta["gold_docs"] == 2
    assert len(docs) == 5
    assert {d.metadata["doc_id"] for d in docs} >= {"gold_a.txt", "gold_b.txt"}
    assert [d.metadata["doc_id"] for d in docs] == [d.metadata["doc_id"] for d in docs_again]


def test_download_skips_existing_files(tmp_path, monkeypatch):
    cache = tmp_path / "techqa"
    corpus = cache / "corpus"
    corpus.mkdir(parents=True)
    (cache / "train.json").write_text("[]")
    (cache / "corpus.zip").write_bytes(b"zip")
    (corpus / "a.txt").write_text("doc")

    def boom(*_args, **_kwargs):
        raise AssertionError("should not download files that are already cached")

    monkeypatch.setattr("scripts.download_techqa.urllib.request.urlretrieve", boom)
    assert download(str(cache)) == str(cache)


def test_threshold_split_is_stratified_and_stable():
    rows = (
        [{"id": f"a{i}", "answerable": True} for i in range(10)]
        + [{"id": f"n{i}", "answerable": False} for i in range(8)]
    )
    tune, held = split_questions(rows, seed=7)
    tune_again, held_again = split_questions(rows, seed=7)

    assert [r["id"] for r in tune] == [r["id"] for r in tune_again]
    assert [r["id"] for r in held] == [r["id"] for r in held_again]
    assert sum(1 for r in tune if r["answerable"]) == 5
    assert sum(1 for r in tune if not r["answerable"]) == 4
    assert {r["id"] for r in tune}.isdisjoint({r["id"] for r in held})
    assert len(tune) + len(held) == 18


def test_threshold_choice_prefers_balanced_accuracy_then_fewer_false_refusals():
    rows = [
        {"answerable": True, "confidence": 0.40},
        {"answerable": True, "confidence": 0.50},
        {"answerable": False, "confidence": 0.10},
        {"answerable": False, "confidence": 0.30},
    ]
    low = score_threshold(rows, 0.20)
    mid = score_threshold(rows, 0.35)
    high = score_threshold(rows, 0.45)

    assert mid["correct_refusals"] == 2
    assert mid["false_refusals"] == 0
    assert mid["balanced_accuracy"] == 1.0
    chosen = pick_threshold([low, mid, high])
    assert chosen["threshold"] == 0.35


def test_oos_questions_are_labeled_and_golden_no_answer_count_is_small():
    with open(ROOT / "eval" / "oos_questions.json") as f:
        oos = json.load(f)
    with open(ROOT / "eval" / "golden_qa.json") as f:
        golden = json.load(f)

    assert all(item["label"] == "out_of_scope" for item in oos)
    assert all("note" in item for item in oos)
    assert len(oos) >= 20
    assert sum(1 for item in golden if item["difficulty"] == "no_answer") == 7


def test_paired_bootstrap_and_recall_match_the_scifact_helpers():
    assert recall_at(["a", "b", "c"], {"b"}, 2) == 1.0
    assert ndcg_at(["a", "b"], {"b"}, 2) > 0
    lo, hi = paired_bootstrap([0.0, 0.0, 1.0], [1.0, 1.0, 1.0], iters=200, seed=7)
    assert lo <= hi
