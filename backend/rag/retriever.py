import math
import os
import re
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

BASE_DIR = Path(__file__).resolve().parents[2]
CHROMA_DIR = BASE_DIR / "backend" / "chroma_db"
COLLECTION_NAME = "campus_policies"

DEFAULT_MAX_DISTANCE = float(os.getenv("RAG_MAX_DISTANCE", "1.25"))

_embeddings_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
_cross_encoder = None
_cross_encoder_checked = False

STOPWORDS = {
    "what", "when", "where", "which", "who", "how", "many", "much", "does",
    "this", "that", "with", "from", "about", "policy", "rules", "rule",
    "campus", "college", "student", "students", "sigma", "institute", "the",
    "and", "for", "are", "can", "per", "any", "into", "their", "have", "must",
    "will", "also", "been", "being", "than", "then", "they", "them", "your",
    "our", "is", "in", "on", "of", "to", "at", "by", "or", "an", "as", "be",
}


def _tokenize(text: str) -> list[str]:
    return [
        w for w in re.findall(r"[a-zA-Z0-9\.\-]+", text.lower())
        if len(w) >= 2 and w not in STOPWORDS
    ]


def _bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def compute_dynamic_k(query: str, min_k: int = 4, max_k: int = 8) -> int:
    """Dynamically pick 4-8 chunks based on query complexity and length."""
    q_lower = query.lower()
    words = q_lower.split()
    multi_markers = sum(
        1 for marker in (" and ", " or ", " compare ", " difference ", " both ", " vs ", " also ", ",")
        if marker in f" {q_lower} "
    )
    k = min_k
    if len(words) >= 8:
        k += 1
    if len(words) >= 14:
        k += 1
    k += min(2, multi_markers)
    return max(min_k, min(max_k, k))


def _lexical_rank(
    query_tokens: list[str],
    all_docs: list[str],
    all_ids: list[str],
) -> dict[str, int]:
    """BM25 sparse lexical ranking across all chunks in ChromaDB."""
    if not query_tokens or not all_docs:
        return {}

    n_docs = len(all_docs)
    doc_tokens_list = [_tokenize(d) for d in all_docs]
    avg_dl = sum(len(t) for t in doc_tokens_list) / max(1, n_docs)

    df: dict[str, int] = {}
    for q_tok in set(query_tokens):
        df[q_tok] = sum(1 for toks in doc_tokens_list if q_tok in toks)

    scored: list[tuple[str, float]] = []
    k1, b = 1.5, 0.75
    for doc_id, toks in zip(all_ids, doc_tokens_list):
        if not toks:
            continue
        dl = len(toks)
        tf_map: dict[str, int] = {}
        for t in toks:
            tf_map[t] = tf_map.get(t, 0) + 1

        score = 0.0
        for q_tok in query_tokens:
            tf = tf_map.get(q_tok, 0)
            if tf == 0:
                continue
            idf = math.log((n_docs - df[q_tok] + 0.5) / (df[q_tok] + 0.5) + 1.0)
            denom = tf + k1 * (1 - b + b * (dl / max(1.0, avg_dl)))
            score += idf * ((tf * (k1 + 1)) / denom)

        if score > 0:
            scored.append((doc_id, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return {doc_id: rank for rank, (doc_id, _) in enumerate(scored, start=1)}


def _get_optional_cross_encoder():
    """Load CrossEncoder only when explicitly enabled via USE_CROSS_ENCODER=true."""
    global _cross_encoder, _cross_encoder_checked
    if _cross_encoder_checked:
        return _cross_encoder
    _cross_encoder_checked = True
    if os.getenv("USE_CROSS_ENCODER", "false").lower() != "true":
        return None
    try:
        from sentence_transformers import CrossEncoder
        model_name = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        _cross_encoder = CrossEncoder(model_name)
    except Exception:
        _cross_encoder = None
    return _cross_encoder


def rerank_chunks(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """Rerank RRF candidates via optional CrossEncoder or lightweight pairwise scorer."""
    if not candidates:
        return []

    cross_encoder = _get_optional_cross_encoder()
    if cross_encoder is not None:
        pairs = [(query, c["content"]) for c in candidates]
        scores = cross_encoder.predict(pairs)
        for c, raw_s in zip(candidates, scores):
            # Sigmoid normalize logits to [0, 1]
            norm_s = 1.0 / (1.0 + math.exp(-float(raw_s)))
            c["rerank_score"] = round(norm_s, 4)
            c["reranker"] = "cross_encoder"
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_k]

    # Lightweight zero-RAM pairwise reranker (AWS Free Tier friendly)
    q_tokens = _tokenize(query)
    q_set = set(q_tokens)
    q_bigrams = _bigrams(q_tokens)
    q_phrase = " ".join(q_tokens)
    max_rrf = max((c.get("rrf_score", 0.0) for c in candidates), default=1.0) or 1.0

    for c in candidates:
        d_tokens = _tokenize(c["content"])
        d_set = set(d_tokens)
        section_tokens = set(_tokenize(c.get("section", "")))

        coverage = len(q_set & d_set) / max(1, len(q_set))
        section_hit = len(q_set & section_tokens) / max(1, len(q_set))
        bigram_overlap = (
            len(q_bigrams & _bigrams(d_tokens)) / max(1, len(q_bigrams))
            if q_bigrams
            else 0.0
        )
        exact_phrase = 1.0 if (len(q_tokens) >= 2 and q_phrase in " ".join(d_tokens)) else 0.0
        norm_rrf = c.get("rrf_score", 0.0) / max_rrf

        score = (
            0.35 * norm_rrf
            + 0.35 * coverage
            + 0.15 * bigram_overlap
            + 0.10 * section_hit
            + 0.05 * exact_phrase
        )
        c["rerank_score"] = round(min(1.0, score), 4)
        c["reranker"] = "pairwise_lexical_rrf"

    candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
    return candidates[:top_k]


def compute_confidence(chunks: list[dict]) -> dict:
    """Estimate retrieval confidence (high/medium/low) to reduce hallucinations."""
    if not chunks:
        return {"level": "low", "score": 0.0}

    top = chunks[0]
    rerank_s = float(top.get("rerank_score", 0.0))
    dist = top.get("distance")
    vec_sim = max(0.0, min(1.0, 1.0 - (float(dist) / 1.5))) if dist is not None else 0.45

    # Also consider support from top-2 chunks
    avg_top2 = sum(float(c.get("rerank_score", 0.0)) for c in chunks[:2]) / min(2, len(chunks))
    score = round(0.45 * vec_sim + 0.35 * rerank_s + 0.20 * avg_top2, 3)

    if score >= 0.62:
        level = "high"
    elif score >= 0.38:
        level = "medium"
    else:
        level = "low"
    return {"level": level, "score": score}


def _build_item(doc_id: str, doc: str, meta: dict, dist: float | None) -> dict:
    source = meta.get("source") or meta.get("filename") or "unknown"
    return {
        "id": doc_id,
        "content": doc,
        "source": source,
        "filename": meta.get("filename", source),
        "document_id": meta.get("document_id", ""),
        "page": meta.get("page", 1),
        "section": meta.get("section", "Overview"),
        "version": meta.get("version", 1),
        "distance": round(float(dist), 3) if dist is not None else None,
    }


def retrieve_policies(
    query: str,
    k: int | None = None,
    max_distance: float = DEFAULT_MAX_DISTANCE,
) -> list[dict]:
    """Full Hybrid RAG Pipeline: Dense (ChromaDB) + BM25 -> RRF -> Reranking."""
    collection = _client.get_or_create_collection(name=COLLECTION_NAME)
    total = collection.count()
    if total == 0:
        return []

    target_k = k if k is not None else compute_dynamic_k(query)
    candidate_k = min(max(target_k * 2, 10), total)

    query_vector = _embeddings_model.embed_query(query)
    vec_res = collection.query(
        query_embeddings=[query_vector],
        n_results=candidate_k,
        include=["documents", "metadatas", "distances"],
    )

    vec_ids = vec_res.get("ids", [[]])[0]
    vec_docs = vec_res.get("documents", [[]])[0]
    vec_metas = vec_res.get("metadatas", [[]])[0]
    vec_dists = vec_res.get("distances", [[]])[0]

    vec_ranks: dict[str, int] = {}
    doc_store: dict[str, dict] = {}
    for rank, (doc_id, doc, meta, dist) in enumerate(
        zip(vec_ids, vec_docs, vec_metas, vec_dists), start=1
    ):
        dist_val = float(dist)
        if dist_val <= max_distance:
            vec_ranks[doc_id] = rank
        doc_store[doc_id] = _build_item(doc_id, doc, meta, dist_val)

    # Sparse BM25 across all chunks so exact codes/numbers are never missed
    all_data = collection.get(include=["documents", "metadatas"])
    all_ids = all_data.get("ids", [])
    all_docs = all_data.get("documents", [])
    all_metas = all_data.get("metadatas", [])

    for doc_id, doc, meta in zip(all_ids, all_docs, all_metas):
        if doc_id not in doc_store:
            doc_store[doc_id] = _build_item(doc_id, doc, meta, None)

    query_tokens = _tokenize(query)
    lex_ranks = _lexical_rank(query_tokens, all_docs, all_ids)

    # Reciprocal Rank Fusion (RRF)
    rrf_k = 60
    candidate_ids = set(vec_ranks.keys()) | set(list(lex_ranks.keys())[:candidate_k])
    fused: list[dict] = []
    for doc_id in candidate_ids:
        score = 0.0
        if doc_id in vec_ranks:
            score += 1.0 / (rrf_k + vec_ranks[doc_id])
        if doc_id in lex_ranks:
            score += 1.0 / (rrf_k + lex_ranks[doc_id])
        item = dict(doc_store[doc_id])
        item["rrf_score"] = round(score, 5)
        fused.append(item)

    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return rerank_chunks(query, fused[: max(target_k * 2, 10)], top_k=target_k)


if __name__ == "__main__":
    test_query = "What is the minimum attendance required for labs and hostel mess rebate?"
    hits = retrieve_policies(test_query)
    conf = compute_confidence(hits)
    print(f"Query: {test_query} | Dynamic K={len(hits)} | Confidence={conf}\n")
    for i, hit in enumerate(hits, 1):
        print(
            f"[{i}] {hit['source']} (p{hit['page']}, {hit['section']}, v{hit['version']}) "
            f"| rrf={hit['rrf_score']} rerank={hit['rerank_score']} dist={hit['distance']}"
        )
        print(hit["content"][:180].replace("\n", " "))
        print("-" * 60)
