"""
Local scorers for refusals, answer correctness and grounding. The choice of
scorer and its threshold live in eval/scorer_config.json, written by
eval/validate_scorers.py.
"""

import json
import os
import re

import numpy as np

from eval.metrics import content_tokens, token_overlap

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
NLI_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"

MINICHECK_MODEL = "lytang/MiniCheck-RoBERTa-Large"
MINICHECK_REVISION = "74c8919647e61ed0f71bc177d94f10930f090068"

CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scorer_config.json")

REFUSAL_RE = re.compile(
    r"\b(i|we) (could ?n[o']t|can ?not|can't|was unable to|am unable to|'m unable to|did ?n[o']t) (find|locate)"
    r"|^\W*(unable to|could ?n[o']t|can ?not|can't) (find|locate|answer)"
    r"|(could ?n[o']t|can ?not|can't|unable to) (find|locate) (that |this |the |any )?(relevant |specific )?"
    r"(information|answer|details)"
    r"|(unable to|can ?not|can't) (answer|provide an answer)"
    r"|(not|isn't|aren't) (mentioned|provided|specified|available|found|included|stated|covered|present) "
    r"(in|within) (the|this|your) (given |provided )?(document|context|handbook|text|passage)"
    r"|(passages?|documents?|context|handbook|text) (provided |given )?(does not|doesn't|do not|don't) "
    r"(mention|provide|contain|specify|include|say|state|cover|have)"
    r"|no (relevant )?information (about|on|regarding|is|was|provided|available|in)",
    re.IGNORECASE,
)

_nli = None
_minicheck = None


def is_refusal(answer):
    """True when the opening of the answer says the information is missing."""
    return bool(REFUSAL_RE.search(answer.replace("\u2019", "'")[:200]))


def load_config():
    with open(CONFIG_PATH) as f:
        return json.load(f)


def nli_model():
    global _nli
    if _nli is None:
        from sentence_transformers import CrossEncoder

        _nli = CrossEncoder(NLI_MODEL, revision=NLI_REVISION, device="cpu", max_length=512)
    return _nli


def entailment(pairs):
    """Entailment probability for (premise, hypothesis) pairs."""
    if not pairs:
        return []
    model = nli_model()
    labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    logits = np.asarray(model.predict(list(pairs), batch_size=16, show_progress_bar=False), dtype=float)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs[:, labels["entailment"]].tolist()


def _flat(text):
    return re.sub(r"\s+", " ", text).strip()


def minicheck_model():
    global _minicheck
    if _minicheck is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MINICHECK_MODEL, revision=MINICHECK_REVISION)
        model = AutoModelForSequenceClassification.from_pretrained(MINICHECK_MODEL, revision=MINICHECK_REVISION)
        _minicheck = (tok, model.float().eval())
    return _minicheck


def support_prob(pairs):
    """MiniCheck probability that the premise supports the claim."""
    if not pairs:
        return []
    import torch

    tok, model = minicheck_model()
    out = []
    for i in range(0, len(pairs), 8):
        batch = pairs[i:i + 8]
        enc = tok([p for p, _ in batch], [c for _, c in batch], truncation="only_first",
                  max_length=512, padding=True, return_tensors="pt")
        with torch.inference_mode():
            out += model(**enc).logits.softmax(-1)[:, 1].tolist()
    return out


# Correctness


def correctness_scores(question, reference, candidate):
    """The question is left out of the NLI input. With a long question on both
    sides, an answer that only repeats it can look entailed."""
    _, recall, f1 = token_overlap(candidate, reference)
    ref, cand = _flat(reference), _flat(candidate)
    forward, backward = entailment([(cand, ref), (ref, cand)])
    nli = (forward + backward) / 2
    return {"token_recall": recall, "token_f1": f1, "nli": nli, "nli_recall_mix": (nli + recall) / 2}


# Grounding and attribution


def split_claims(answer, limit=10):
    parts = re.split(r"(?<=[.!?])\s+|\n+", answer)
    claims = []
    for part in parts:
        part = re.sub(r"^\s*(?:[-*•#]+|\d+[.)])\s*", "", part).replace("**", "").strip()
        if len(part.split()) >= 3 and not part.endswith(":"):
            claims.append(part)
    return (claims or [_flat(answer)])[:limit]


def attribute(answer, chunks, top=2):
    """For each claim return (claim, support, chunk index) for its best
    supporting chunk among the `top` chunks sharing the most words with it."""
    claims = split_claims(answer)
    texts = [_flat(c) for c in chunks]
    chunk_tokens = [set(content_tokens(t)) for t in texts]
    pairs, owner = [], []
    for i, claim in enumerate(claims):
        toks = set(content_tokens(claim))
        for j in sorted(range(len(texts)), key=lambda j: -len(toks & chunk_tokens[j]))[:top]:
            pairs.append((texts[j], claim))
            owner.append((i, j))
    best = [(-1.0, 0)] * len(claims)
    for (i, j), score in zip(owner, support_prob(pairs)):
        if score > best[i][0]:
            best[i] = (score, j)
    return [(c, s, j) for c, (s, j) in zip(claims, best)]


def grounding_scores(attributed):
    values = [s for _, s, _ in attributed]
    return {"minicheck_min": min(values), "minicheck_mean": sum(values) / len(values)}


# Configured decisions


def is_correct(scores):
    cfg = load_config()["correctness"]
    return scores[cfg["scorer"]] >= cfg["threshold"]


def grounding_score(attributed):
    return grounding_scores(attributed)[load_config()["grounding"]["scorer"]]


def is_grounded(score):
    return score >= load_config()["grounding"]["threshold"]


def cited_chunks(attributed):
    """Indexes of chunks that best support at least one supported claim."""
    threshold = load_config()["grounding"]["claim_threshold"]
    return sorted({j for _, s, j in attributed if s >= threshold})


def describe():
    cfg = load_config()
    out = {k: f"{cfg[k]['scorer']} >= {cfg[k]['threshold']:.3f} ({cfg[k]['model']})" for k in ("correctness", "grounding")}
    out["citations"] = f"best chunk per claim with support >= {cfg['grounding']['claim_threshold']:.2f} ({MINICHECK_MODEL})"
    return out


def warm_up():
    nli_model()
    minicheck_model()
