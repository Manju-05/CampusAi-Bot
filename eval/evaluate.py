"""Evaluation suite for Campus AI: Retrieval, Answer Quality, and Performance metrics."""
import argparse
import json
import math
import time
from pathlib import Path

from backend.rag.retriever import retrieve_policies, compute_confidence
from backend.db.queries import (
    get_semester_cgpa_trends,
    get_subject_failure_rates,
    get_department_attendance_analysis,
    get_students_below_attendance,
    get_faculty_directory,
)

DATASET_PATH = Path(__file__).resolve().parent / "test_dataset.json"
REPORT_PATH = Path(__file__).resolve().parent / "last_report.json"

REFUSAL_PHRASES = (
    "don't have that information",
    "do not have that information",
    "not available",
    "no relevant",
    "not found",
    "cannot find",
    "no student or subject",
    "don't know",
    "do not know",
    "unable to find",
)


def dcg(relevances: list[int]) -> float:
    return sum((2 ** r - 1) / math.log2(idx + 2) for idx, r in enumerate(relevances))


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((p / 100.0) * len(s))) - 1))
    return round(s[idx], 3)


def eval_retrieval(dataset: list[dict], k: int = 5) -> dict:
    policy_qs = [q for q in dataset if q["category"] == "policy"]
    recalls, precisions, mrrs, ndcgs, latencies = [], [], [], [], []
    failures = 0

    for item in policy_qs:
        t0 = time.perf_counter()
        try:
            hits = retrieve_policies(item["question"], k=k)
        except Exception:
            failures += 1
            continue
        latencies.append((time.perf_counter() - t0) * 1000)

        expected = set(item["expected_sources"])
        retrieved_sources = [h["source"] for h in hits]
        unique_hits = len(expected & set(retrieved_sources))
        rels = [1 if s in expected else 0 for s in retrieved_sources]

        recalls.append(unique_hits / max(1, len(expected)))
        precisions.append(sum(rels) / max(1, len(hits)))

        rr = 0.0
        for idx, r in enumerate(rels, start=1):
            if r == 1:
                rr = 1.0 / idx
                break
        mrrs.append(rr)

        ideal = sorted(rels, reverse=True)
        ndcgs.append(dcg(rels) / dcg(ideal) if dcg(ideal) > 0 else 0.0)

    n = max(1, len(recalls))
    return {
        "questions_evaluated": len(recalls),
        f"recall@{k}": round(sum(recalls) / n, 4),
        f"precision@{k}": round(sum(precisions) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        f"ndcg@{k}": round(sum(ndcgs) / n, 4),
        "avg_retrieval_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        "p95_retrieval_ms": percentile(latencies, 95),
        "api_failure_rate": round(failures / max(1, len(policy_qs)), 4),
    }


def eval_sql_analytics() -> dict:
    trends = get_semester_cgpa_trends()
    cse_trends = get_semester_cgpa_trends("CSE")
    failures = get_subject_failure_rates(limit=5)
    dept_att = get_department_attendance_analysis(threshold=75.0)
    low_att = get_students_below_attendance(threshold=75.0, department="CSE")
    fac = get_faculty_directory("AIML")
    return {
        "semester_trend_rows": len(trends),
        "cse_trend_rows": len(cse_trends),
        "top_failure_subjects": len(failures),
        "departments_analyzed": len(dept_att),
        "cse_below_75_count": low_att["total_below_threshold"],
        "aiml_faculty_count": len(fac),
        "all_checks_passed": all([
            len(trends) >= 4,
            len(cse_trends) >= 4,
            len(failures) >= 1,
            len(dept_att) == 8,
            len(fac) >= 2,
        ]),
    }


def eval_end_to_end(dataset: list[dict], limit: int | None = None) -> dict:
    from backend.agent.graph import campus_agent

    subset = dataset[:limit] if limit else dataset
    latencies = []
    failures = 0
    route_matches = 0
    route_total = 0
    correct_count = 0
    correct_total = 0
    citation_hits = 0
    citation_total = 0
    hallucinations = 0
    unanswerable_total = 0
    est_tokens = 0

    for item in subset:
        t0 = time.perf_counter()
        try:
            res = campus_agent.invoke({
                "question": item["question"],
                "history": item.get("history", []),
            })
        except Exception:
            failures += 1
            continue
        latencies.append((time.perf_counter() - t0) * 1000)

        answer = (res.get("answer") or "").lower()
        sources = res.get("sources") or []
        est_tokens += (len(item["question"]) + len(answer)) // 4

        if item.get("expected_route"):
            route_total += 1
            if res.get("route") == item["expected_route"]:
                route_matches += 1

        if item.get("unanswerable"):
            unanswerable_total += 1
            refused = any(p in answer for p in REFUSAL_PHRASES)
            if not refused:
                hallucinations += 1
        else:
            expected_kws = item.get("expected_keywords", [])
            if expected_kws:
                correct_total += 1
                hits = sum(1 for kw in expected_kws if kw.lower() in answer)
                if hits / len(expected_kws) >= 0.5:
                    correct_count += 1

            expected_srcs = item.get("expected_sources", [])
            if expected_srcs:
                citation_total += 1
                src_blob = " ".join(sources).lower()
                if all(es.lower().replace(".txt", "") in src_blob for es in expected_srcs):
                    citation_hits += 1

    return {
        "evaluated": len(subset),
        "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 1),
        "p95_latency_ms": percentile(latencies, 95),
        "api_failure_rate": round(failures / max(1, len(subset)), 4),
        "estimated_output_tokens": est_tokens,
        "route_accuracy": round(route_matches / max(1, route_total), 4),
        "correctness_rate": round(correct_count / max(1, correct_total), 4),
        "citation_accuracy": round(citation_hits / max(1, citation_total), 4),
        "hallucination_rate": round(hallucinations / max(1, unanswerable_total), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Campus AI Bot")
    parser.add_argument("--k", type=int, default=5, help="Cutoff K for retrieval metrics")
    parser.add_argument("--with-llm", action="store_true", help="Run full LangGraph end-to-end eval")
    parser.add_argument("--limit", type=int, default=None, help="Limit end-to-end test count")
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    report = {
        "dataset_size": len(dataset),
        "retrieval": eval_retrieval(dataset, k=args.k),
        "sql_analytics": eval_sql_analytics(),
    }
    if args.with_llm:
        report["end_to_end"] = eval_end_to_end(dataset, limit=args.limit)

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nSaved evaluation report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
