"""
Check the local answer scorers against public human labels.

Correctness: EVOUNA (Natural Questions, verbose model answers) and MOCHA
(reading comprehension answers). Grounding: RAGTruth QA responses, leaving
out refusals because the eval does not score those for grounding.

Scorers and thresholds are chosen on a calibration sample. Agreement is
reported on a separate held-out sample. Samples are balanced by label.

    python eval/validate_scorers.py
    python eval/validate_scorers.py --save-config  # store the chosen scorers
"""

import argparse
import io
import json
import os
import random
import re
import sys
import tarfile
import urllib.request
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from eval import scorers
from eval.metrics import auroc, best_threshold, bootstrap_ci, cohen_kappa, rate

CACHE_DIR = os.path.join(ROOT, "eval", ".cache", "validation")
RESULTS_DIR = os.path.join(ROOT, "eval", "results")
RAW = "https://raw.githubusercontent.com"
RAGTRUTH = f"{RAW}/ParticleMedia/RAGTruth/c103204b9ce28d6bbad859304bf30de72b8ed8fe/dataset"
SOURCES = {
    "evouna_nq.json": f"{RAW}/wangcunxiang/QA-Eval/90007d39d4ef0720984f80d56a586c66d6241e70/EVOUNA/NQ.json",
    "mocha.tar.gz": f"{RAW}/anthonywchen/MOCHA/18c74cd7f8c2ffccf64bb97b371bee10cd10a98a/data/mocha.tar.gz",
    "ragtruth_response.jsonl": f"{RAGTRUTH}/response.jsonl",
    "ragtruth_source.jsonl": f"{RAGTRUTH}/source_info.jsonl",
}
SEED = 7


def fetch(name):
    path = os.path.join(CACHE_DIR, name)
    if not os.path.exists(path):
        os.makedirs(CACHE_DIR, exist_ok=True)
        print(f"Downloading {name}")
        urllib.request.urlretrieve(SOURCES[name], path + ".part")
        os.replace(path + ".part", path)
    return path


def balanced_sample(items, n, seed=SEED):
    rng = random.Random(seed)
    out = []
    for label in (True, False):
        group = sorted((i for i in items if i["label"] == label), key=lambda i: i["id"])
        rng.shuffle(group)
        out += group[: n // 2]
    return out


def load_evouna():
    """One answer per question. Even rows calibrate, odd rows are held out."""
    with open(fetch("evouna_nq.json"), encoding="utf-8") as f:
        rows = json.load(f)
    rng = random.Random(SEED)
    systems = ["answer_gpt35", "answer_chatgpt", "answer_gpt4"]
    splits = ([], [])
    for i, row in enumerate(rows):
        system = rng.choice(systems)
        label = row.get(system.replace("answer_", "judge_"))
        if row.get("improper") or not isinstance(label, bool) or not row.get(system):
            continue
        splits[i % 2].append({
            "id": f"evouna-{i}", "question": row["question"],
            "references": [r.strip() for r in row["golden_answer"].split("/") if r.strip()] or [row["golden_answer"]],
            "candidate": row[system], "label": label,
        })
    return splits


def _mocha(tar, split):
    data = json.load(io.TextIOWrapper(tar.extractfile(f"mocha/{split}.json"), encoding="utf-8"))
    items = []
    for subset, rows in data.items():
        for key, row in rows.items():
            if row["score"] == 3:
                continue
            items.append({
                "id": f"mocha-{split}-{subset}-{key}", "question": row["question"],
                "references": [row["reference"]], "candidate": row["candidate"], "label": row["score"] > 3,
            })
    return items


def load_mocha():
    """Mean human score above 3 of 5 is correct, below 3 is incorrect, 3 is dropped."""
    with tarfile.open(fetch("mocha.tar.gz")) as tar:
        return _mocha(tar, "train"), _mocha(tar, "dev")


def load_ragtruth():
    """QA responses of good quality that are not refusals. label is True when
    humans marked no hallucination."""
    with open(fetch("ragtruth_source.jsonl"), encoding="utf-8") as f:
        sources = {s["source_id"]: s for s in map(json.loads, f) if s["task_type"] == "QA"}
    splits = {"train": [], "test": []}
    with open(fetch("ragtruth_response.jsonl"), encoding="utf-8") as f:
        for row in map(json.loads, f):
            src = sources.get(row["source_id"])
            if src is None or row["quality"] != "good" or scorers.is_refusal(row["response"]):
                continue
            passages = [p.strip() for p in re.split(r"passage \d+:", src["source_info"]["passages"]) if p.strip()]
            splits[row["split"]].append({
                "id": f"ragtruth-{row['id']}", "question": src["source_info"]["question"],
                "chunks": passages, "answer": row["response"], "label": not row["labels"],
            })
    return splits["train"], splits["test"]


def score_correctness(items):
    for item in items:
        per_ref = [scorers.correctness_scores(item["question"], ref, item["candidate"]) for ref in item["references"]]
        item["scores"] = {k: max(s[k] for s in per_ref) for k in per_ref[0]}


def score_grounding(items):
    for item in items:
        item["scores"] = scorers.grounding_scores(scorers.attribute(item["answer"], item["chunks"]))


def _cols(items, name):
    return [i["scores"][name] for i in items], [i["label"] for i in items]


def agreement(items, name, threshold):
    scores, labels = _cols(items, name)
    pairs = list(zip([s >= threshold for s in scores], labels))

    def kappa(xs):
        return cohen_kappa([p for p, _ in xs], [a for _, a in xs])

    lo, hi = bootstrap_ci(pairs, kappa)
    return {
        "threshold": round(threshold, 4),
        "auroc": round(auroc(scores, labels), 4),
        "accuracy": rate(sum(p == a for p, a in pairs), len(pairs)),
        "kappa": round(kappa(pairs), 4),
        "kappa_ci95": [round(lo, 4), round(hi, 4)],
    }


def evaluate_task(sets):
    """sets: {name: (calibration, heldout)}. One shared threshold per scorer,
    fitted on the pooled calibration items. The scorer with the best mean
    calibration AUROC is chosen."""
    pooled = [i for cal, _ in sets.values() for i in cal]
    names = list(pooled[0]["scores"])
    thresholds = {n: best_threshold(*_cols(pooled, n)) for n in names}
    cal_auc = {n: sum(auroc(*_cols(cal, n)) for cal, _ in sets.values()) / len(sets) for n in names}
    chosen = max(names, key=lambda n: cal_auc[n])
    return {
        "chosen": chosen,
        "threshold": round(thresholds[chosen], 4),
        "calibration_auroc": {n: round(v, 4) for n, v in cal_auc.items()},
        "heldout": {d: {n: agreement(held, n, thresholds[n]) for n in names} for d, (_, held) in sets.items()},
    }


def render(report):
    lines = [
        "# Scorer agreement with human labels",
        "",
        f"Command: `{report['command']}`",
        "",
        f"Correctness NLI model: {report['nli_model']}. Grounding model: {report['grounding_model']}.",
        f"Each dataset contributes {report['n_calibration']} calibration and {report['n_heldout']} held-out items, "
        "half positive and half negative, so chance accuracy is 0.5.",
        "",
    ]
    for task in ("correctness", "grounding"):
        r = report[task]
        lines += [f"## {task.capitalize()}", "", f"Chosen on calibration: **{r['chosen']}** >= {r['threshold']:.3f}", "",
                  "| Held-out set | Scorer | Calib. AUROC | AUROC | Accuracy | Cohen's kappa |", "|---|---|---|---|---|---|"]
        for d, rows in r["heldout"].items():
            for n, a in rows.items():
                acc = a["accuracy"]
                lines.append(
                    f"| {d} | {n} | {r['calibration_auroc'][n]:.3f} | {a['auroc']:.3f} | "
                    f"{acc['value']:.3f} [{acc['ci95'][0]:.2f}, {acc['ci95'][1]:.2f}] | "
                    f"{a['kappa']:.3f} [{a['kappa_ci95'][0]:.2f}, {a['kappa_ci95'][1]:.2f}] |")
        lines.append("")
    return "\n".join(lines)


def main():
    argv = sys.argv[1:]
    p = argparse.ArgumentParser()
    p.add_argument("--calibration", type=int, default=100)
    p.add_argument("--heldout", type=int, default=100)
    p.add_argument("--save-config", action="store_true", help="write the chosen scorers to eval/scorer_config.json")
    args = p.parse_args(argv)

    def sample(loader):
        cal, held = loader()
        return balanced_sample(cal, args.calibration), balanced_sample(held, args.heldout)

    corr = {"EVOUNA-NQ": sample(load_evouna), "MOCHA": sample(load_mocha)}
    ground = {"RAGTruth-QA": sample(load_ragtruth)}
    for name, parts in {**corr, **ground}.items():
        print(f"Scoring {name}", flush=True)
        for part in parts:
            score_grounding(part) if name in ground else score_correctness(part)

    report = {
        "command": " ".join(["python eval/validate_scorers.py", *argv]),
        "nli_model": scorers.NLI_MODEL, "grounding_model": scorers.MINICHECK_MODEL,
        "n_calibration": args.calibration, "n_heldout": args.heldout, "seed": SEED,
        "correctness": evaluate_task(corr), "grounding": evaluate_task(ground),
        "items": {d: [{"id": i["id"], "split": split, "label": i["label"],
                       "scores": {k: round(v, 4) for k, v in i["scores"].items()}}
                      for split, part in zip(("calibration", "heldout"), parts) for i in part]
                  for d, parts in {**corr, **ground}.items()},
    }
    stamp = f"scorer_validation_{datetime.now():%Y%m%d_%H%M%S}"
    with open(os.path.join(RESULTS_DIR, stamp + ".json"), "w") as f:
        json.dump(report, f, indent=1)
    text = render(report)
    with open(os.path.join(RESULTS_DIR, stamp + ".md"), "w") as f:
        f.write(text)
    print(text)

    if args.save_config:
        config = {"source": f"eval/results/{stamp}.json"}
        for task in ("correctness", "grounding"):
            name = report[task]["chosen"]
            model = "lexical" if name.startswith("token") else scorers.NLI_MODEL
            config[task] = {"scorer": name, "threshold": report[task]["threshold"], "model": model}
        # 0.5 is MiniCheck's own decision boundary for a single claim.
        config["grounding"].update(model=scorers.MINICHECK_MODEL, claim_threshold=0.5)
        with open(scorers.CONFIG_PATH, "w") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
    print(f"Saved: eval/results/{stamp}.md")


if __name__ == "__main__":
    main()
