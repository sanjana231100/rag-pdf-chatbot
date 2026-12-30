from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from typing import List, Optional
import re
import numpy as np
import snowballstemmer

_stemmer = snowballstemmer.stemmer("english")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Hyphen, underscore, dot, or slash joining two alphanumeric runs: ETCH-07,
# MQRC_NOT_AUTHORIZED, CVE-2017-3156, 4.1.1.1, managesdk.sh.
_ID_RE = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)+")

# TechQA and SciFact intervals for this option both include zero, so it stays off.
KEEP_WHOLE_IDS = False


def tokenize(text: str, keep_whole_ids: Optional[bool] = None) -> List[str]:
    """
    Lowercase, split on non-alphanumerics, and stem.
    "Cells," and "cell" both become "cell", so punctuation and plurals
    no longer block keyword matches.

    When keep_whole_ids is true, also keep the unsplit identifier
    (etch-07 as well as etch and 07). The default follows KEEP_WHOLE_IDS.
    """
    if keep_whole_ids is None:
        keep_whole_ids = KEEP_WHOLE_IDS
    lowered = text.lower()
    tokens = _stemmer.stemWords(_TOKEN_RE.findall(lowered))
    if keep_whole_ids:
        tokens.extend(_ID_RE.findall(lowered))
    return tokens


def build_bm25_index(chunks: List[Document], keep_whole_ids: Optional[bool] = None) -> BM25Okapi:
    """
    Build a BM25 index from a list of Document chunks.
    Tokenises each chunk with tokenize().

    Args:
        chunks: list of Document objects from ingest.py
        keep_whole_ids: override KEEP_WHOLE_IDS for this index

    Returns:
        a BM25Okapi index ready for keyword search
    """
    tokenised = [tokenize(chunk.page_content, keep_whole_ids=keep_whole_ids) for chunk in chunks]
    return BM25Okapi(tokenised)


def bm25_search(
    bm25_index: BM25Okapi,
    chunks: List[Document],
    query: str,
    k: int = 20,
    keep_whole_ids: Optional[bool] = None
) -> List[tuple]:
    """
    Run BM25 keyword search over the chunks.

    Args:
        bm25_index : the BM25Okapi index from build_bm25_index()
        chunks     : the original list of Document objects
        query      : the user's question
        k          : number of results to return

    Returns:
        list of (Document, bm25_score) tuples sorted by score descending
    """
    tokenised_query = tokenize(query, keep_whole_ids=keep_whole_ids)
    scores = bm25_index.get_scores(tokenised_query)

    top_k_indices = np.argsort(scores)[::-1][:k]

    results = []
    for idx in top_k_indices:
        if scores[idx] > 0:
            results.append((chunks[idx], float(scores[idx])))

    return results


def reciprocal_rank_fusion(
    semantic_results: List[Document],
    bm25_results: List[tuple],
    k: int = 60,
    top_n: int = 20
) -> List[Document]:
    """
    Combine semantic and BM25 results using Reciprocal Rank Fusion.

    RRF score = 1/(k + rank_in_semantic) + 1/(k + rank_in_bm25)
    Chunks appearing in both lists get a double boost.

    Args:
        semantic_results : list of Documents from ChromaDB similarity search
        bm25_results     : list of (Document, score) tuples from bm25_search()
        k                : RRF constant (60 is standard)
        top_n            : number of fused results to return

    Returns:
        list of Documents sorted by RRF score descending
    """
    rrf_scores = {}
    doc_map = {}

    for rank, doc in enumerate(semantic_results):
        key = doc.page_content[:100]
        rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank + 1)
        doc_map[key] = doc

    for rank, (doc, _) in enumerate(bm25_results):
        key = doc.page_content[:100]
        rrf_scores[key] = rrf_scores.get(key, 0) + 1 / (k + rank + 1)
        doc_map[key] = doc

    sorted_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)

    return [doc_map[key] for key in sorted_keys[:top_n]]


def hybrid_search(
    vectorstore,
    bm25_index: BM25Okapi,
    chunks: List[Document],
    query: str,
    top_n: int = 20,
    keep_whole_ids: Optional[bool] = None
) -> List[Document]:
    """
    Full hybrid search pipeline: semantic + BM25 + RRF fusion.

    Args:
        vectorstore : Chroma vectorstore object
        bm25_index  : BM25Okapi index
        chunks      : original list of Document chunks
        query       : user's question
        top_n       : number of candidates to return before reranking

    Returns:
        list of top_n Documents sorted by RRF score
    """
    semantic_results = vectorstore.similarity_search(query, k=top_n)

    bm25_results = bm25_search(bm25_index, chunks, query, k=top_n, keep_whole_ids=keep_whole_ids)

    fused_results = reciprocal_rank_fusion(
        semantic_results,
        bm25_results,
        top_n=top_n
    )

    return fused_results