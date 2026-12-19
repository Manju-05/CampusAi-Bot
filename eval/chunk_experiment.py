"""Compare RAG chunk sizes (400, 600, 800) using BM25 + pairwise reranking offline."""
import json
import math
from pathlib import Path

from backend.rag.ingest import POLICIES_DIR, chunk_document
from backend.rag.retriever import _lexical_rank, _tokenize, rerank_chunks

DATASET_PATH = Path(__file__).resolve().parent / "test_dataset.json"


def dcg(relevances: list[int]) -> float:
    return sum((2 ** r - 1) / math.log2(idx + 2) for idx, r in enumerate(relevances))


def evaluate_chunk_size(chunk_size: int, questions: list[dict], k: int = 5) -> dict:
    overlap = int(chunk_size * 0.2)
    files = sorted(list(POLICIES_DIR.glob("*.txt")) + list(POLICIES_DIR.glob("*.pdf")))

    all_chunks: list[str] = []
    all_metas: list[dict] = []
    all_ids: list[str] = []

    for f in files:
        c, m, i = chunk_document(f, version=1, chunk_size=chunk_size, chunk_overlap=overlap)
        all_chunks.extend(c)
        all_metas.extend(m)
        all_ids.extend(i)

    doc_map = {
        doc_id: {
            "id": doc_id,
            "content": doc,
            "source": meta["source"],
            "section": meta["section"],
            "page": meta["page"],
        }
        for doc_id, doc, meta in zip(all_ids, all_chunks, all_metas)
    }

    recalls, precisions, mrrs, ndcgs = [], [], [], []
    for item in questions:
        expected = set(item["expected_sources"])
        q_tokens = _tokenize(item["question"])
        lex_ranks = _lexical_rank(q_tokens, all_chunks, all_ids)
        ranked_ids = sorted(lex_ranks.keys(), key=lambda x: lex_ranks[x])[: k * 2]

        candidates = []
        for did in ranked_ids:
            entry = dict(doc_map[did])
            entry["rrf_score"] = 1.0 / (60 + lex_ranks[did])
            candidates.append(entry)

        top = rerank_chunks(item["question"], candidates, top_k=k)
        retrieved_sources = [t["source"] for t in top]
        unique_hits = len(expected & set(retrieved_sources))
        rels = [1 if s in expected else 0 for s in retrieved_sources]

        recalls.append(unique_hits / max(1, len(expected)))
        precisions.append(sum(rels) / k)

        rr = 0.0
        for idx, r in enumerate(rels, start=1):
            if r == 1:
                rr = 1.0 / idx
                break
        mrrs.append(rr)

        ideal = sorted(rels, reverse=True)
        ndcgs.append(dcg(rels) / dcg(ideal) if dcg(ideal) > 0 else 0.0)

    n = max(1, len(questions))
    return {
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "total_chunks": len(all_chunks),
        f"recall@{k}": round(sum(recalls) / n, 4),
        f"precision@{k}": round(sum(precisions) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        f"ndcg@{k}": round(sum(ndcgs) / n, 4),
    }


def main():
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    policy_qs = [q for q in dataset if q["category"] == "policy"]

    print(f"Running chunk size experiment across {len(policy_qs)} policy questions (K=5)...\n")
    print(f"{'Size':>6} | {'Overlap':>7} | {'Chunks':>6} | {'Recall@5':>8} | {'Prec@5':>7} | {'MRR':>7} | {'nDCG@5':>7}")
    print("-" * 68)
    for size in (400, 600, 800):
        res = evaluate_chunk_size(size, policy_qs, k=5)
        print(
            f"{res['chunk_size']:>6} | {res['chunk_overlap']:>7} | {res['total_chunks']:>6} | "
            f"{res['recall@5']:>8.4f} | {res['precision@5']:>7.4f} | {res['mrr']:>7.4f} | {res['ndcg@5']:>7.4f}"
        )


if __name__ == "__main__":
    main()
