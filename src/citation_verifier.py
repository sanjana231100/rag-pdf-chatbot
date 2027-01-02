from langchain_core.documents import Document
from typing import List, Dict
from dotenv import load_dotenv
import json
import os
import re

from src.llm import is_timeout, shared_chat_model

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")


MAX_CLAIMS = 10


def get_llm():
    return shared_chat_model(LLM_MODEL, max_tokens=200)


def verify_citation(
    claim: str,
    source_chunk: str,
    llm
) -> bool:
    """
    Use an LLM to verify whether a source chunk actually supports a claim.

    Args:
        claim        : a single sentence or claim from the LLM's answer
        source_chunk : the text of the source chunk being cited
        llm          : the ChatGroq LLM instance

    Returns:
        True if the chunk supports the claim, False otherwise
    """
    prompt = f"""You are a fact-checking assistant. Your job is to determine whether 
a source passage supports a given claim.

Claim: {claim}

Source passage: {source_chunk}

Does the source passage directly support the claim? 
Answer with only YES or NO."""

    response = llm.invoke(prompt)
    answer = response.content.strip().upper()
    return re.match(r"YES\b", answer) is not None


def extract_claims(answer: str) -> List[str]:
    """
    Split an answer into individual claims/sentences for verification.

    Args:
        answer : the LLM's full answer string

    Returns:
        list of individual claim strings
    """
    sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
    claims = [s.strip() for s in sentences if len(s.strip()) > 20]
    return claims


def answer_claims(answer: str) -> List[str]:
    """
    Split an answer into claims for the batched check. Short sentences and
    list items are kept. A fragment of one word joins the claim before it.
    """
    claims = []
    for line in answer.strip().splitlines():
        line = re.sub(r"^\s*(?:[-*•]+|#+|\d+[.)])\s+", "", line).strip()
        for part in re.split(r'(?<=[.!?])\s+', line):
            part = part.strip()
            if not re.search(r"\w", part):
                continue
            if len(part.split()) < 2 and claims:
                claims[-1] = f"{claims[-1]} {part}"
            else:
                claims.append(part)
    if len(claims) > 1 and len(claims[0].split()) < 2:
        claims[:2] = [f"{claims[0]} {claims[1]}"]
    return claims


BATCH_PROMPT = """You check whether source passages support claims.

Sources:
{sources}

Claims:
{claims}

For each claim, list the numbers of the sources that directly support it. Use an empty list when none does.
Reply with only a JSON object that maps each claim number to a list of source numbers. The keys must be exactly: {keys}."""


def _parse_support(text, n_claims, n_sources):
    """Return {claim index: set of source indexes}. A malformed reply raises.
    Numbers that match no claim or source are ignored."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise ValueError("no JSON in citation reply")
    data = json.loads(match.group())
    if not isinstance(data, dict):
        raise ValueError("citation reply is not an object")
    support = {}
    for key, value in data.items():
        claim = int(key)
        if isinstance(value, list):
            value = [int(s) if isinstance(s, str) and s.isdigit() else s for s in value]
        if not isinstance(value, list) or any(type(s) is not int for s in value):
            raise ValueError("unexpected source list in citation reply")
        if 1 <= claim <= n_claims:
            support[claim - 1] = {s - 1 for s in value if 1 <= s <= n_sources}
    if not support:
        raise ValueError("citation reply covers no claims")
    return support


def verify_sources(
    answer: str,
    source_documents: List[Document],
    max_claims: int = MAX_CLAIMS,
    llm=None,
    timeout=None
) -> Dict:
    """
    Check in one model call which source documents support which claims.

    The judge sees every chunk in full. A source is verified when it supports
    at least one claim. Errors and malformed replies leave every source
    unverified.

    Returns:
        dict with:
            "verified_sources"   : Documents that support at least one claim
            "unverified_sources" : Documents that support none
            "verification_rate"  : share of sources verified
            "claims"             : [{"claim": str, "sources": [indexes into source_documents]}]
            "unsupported_claims" : checked claims that no source supports
            "unchecked_claims"   : number of claims beyond max_claims
            "status"             : "ok", "error", "timeout" or "skipped"
    """
    result = {
        "verified_sources": [],
        "unverified_sources": list(source_documents),
        "verification_rate": 0.0 if source_documents else 1.0,
        "claims": [],
        "unsupported_claims": [],
        "unchecked_claims": 0,
        "status": "skipped",
    }
    if not source_documents or not answer or not answer.strip():
        return result

    claims = answer_claims(answer) or [answer.strip()]
    result["unchecked_claims"] = max(0, len(claims) - max_claims)
    claims = claims[:max_claims]
    prompt = BATCH_PROMPT.format(
        sources="\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(source_documents, 1)),
        claims="\n".join(f"{i}. {c}" for i, c in enumerate(claims, 1)),
        keys=", ".join(f'"{i}"' for i in range(1, len(claims) + 1)),
    )
    try:
        llm = llm or get_llm()
        response = llm.invoke(prompt) if timeout is None else llm.invoke(prompt, timeout=timeout)
        support = _parse_support(response.content, len(claims), len(source_documents))
    except Exception as e:
        result["status"] = "timeout" if is_timeout(e) else "error"
        return result

    cited = set().union(*support.values()) if support else set()
    result["verified_sources"] = [d for i, d in enumerate(source_documents) if i in cited]
    result["unverified_sources"] = [d for i, d in enumerate(source_documents) if i not in cited]
    result["verification_rate"] = round(len(cited) / len(source_documents), 2)
    result["claims"] = [{"claim": c, "sources": sorted(support.get(i, ()))} for i, c in enumerate(claims)]
    result["unsupported_claims"] = [c["claim"] for c in result["claims"] if not c["sources"]]
    result["status"] = "ok"
    return result
