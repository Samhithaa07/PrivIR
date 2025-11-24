# src/baseline.py
from __future__ import annotations
import time
import csv
from pathlib import Path
from typing import List, Dict, Optional
import json
import numpy as np

from src.search import SearchEngine
from src.utils import load_config, get_logger, timed

log = get_logger()


def load_queries(path: str, limit: Optional[int] = None) -> List[Dict]:
    """Load queries from JSON file; each query must have 'id', 'query', 'relevant_docs'."""
    queries = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for i, obj in enumerate(json.load(f)):
                if not all(k in obj for k in ("id", "query", "relevant_docs")):
                    log().warning(f"Skipping invalid query object: {obj}")
                    continue
                queries.append(obj)
                if limit and i + 1 >= limit:
                    break
    except Exception as e:
        log().error(f"Failed to load queries from {path}: {e}")
        raise
    if not queries:
        raise ValueError("No valid queries loaded.")
    return queries


def compute_metrics(results: List[int], relevant: List[int], k: int = 10) -> Dict[str, float]:
    """Compute Recall@k, Precision@k, MRR@k."""
    results = results[:k]
    relevant_set = set(relevant)
    hits = [r for r in results if r in relevant_set]

    recall = len(hits) / max(len(relevant), 1)
    precision = len(hits) / k
    mrr = next((1.0 / (rank + 1) for rank, r in enumerate(results) if r in relevant_set), 0.0)

    return {"recall": recall, "precision": precision, "mrr": mrr}


@timed("Baseline evaluation")
def run_baseline(
    query_path: str,
    k: int = 10,
    top_k_search: Optional[int] = None,
    limit: Optional[int] = None,
    mode: str = "hybrid",
    save_per_query: bool = False,
    log_progress: bool = True,
):
    """Run baseline search evaluation using SearchEngine."""
    cfg = load_config()
    se = SearchEngine()
    queries = load_queries(query_path, limit)

    metrics_list = []
    latencies = []
    per_query_results = {}

    for idx, q in enumerate(queries, start=1):
        query_text = q["query"]
        relevant = q["relevant_docs"]

        start = time.perf_counter()
        try:
            results = se.search(query_text, mode=mode, k=top_k_search)
        except Exception as e:
            log().error(f"Search failed for query {q['id']}: {e}")
            results = []
        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        retrieved_ids = [r.get("id") for r in results if "id" in r]
        metrics = compute_metrics(retrieved_ids, relevant, k)
        metrics.update({"query_id": q["id"], "latency": elapsed})
        metrics_list.append(metrics)

        if save_per_query:
            per_query_results[q["id"]] = results

        if log_progress and idx % 50 == 0:
            log().info(f"Processed {idx}/{len(queries)} queries...")

    # Aggregate metrics
    n = len(metrics_list)
    avg_recall = np.mean([m["recall"] for m in metrics_list])
    avg_precision = np.mean([m["precision"] for m in metrics_list])
    avg_mrr = np.mean([m["mrr"] for m in metrics_list])
    p50_latency = np.percentile(latencies, 50)
    p95_latency = np.percentile(latencies, 95)

    log().info(f"Evaluated {n} queries")
    log().info(f"Average Recall@{k}: {avg_recall:.4f}")
    log().info(f"Average Precision@{k}: {avg_precision:.4f}")
    log().info(f"Average MRR@{k}: {avg_mrr:.4f}")
    log().info(f"Latency p50: {p50_latency:.4f}s, p95: {p95_latency:.4f}s")

    # Save metrics CSV
    results_dir = Path(cfg.get("artifacts", {}).get("results", "artifacts/results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = int(time.time())
    out_path = results_dir / f"baseline_metrics_{mode}_{k}_{timestamp}.csv"

    fieldnames = ["query_id", "recall", "precision", "mrr", "latency"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics_list)

    log().info(f"Metrics saved to {out_path}")

    # Save detailed per-query results
    if save_per_query and per_query_results:
        detailed_path = results_dir / f"baseline_results_{mode}_{k}_{timestamp}.json"
        with detailed_path.open("w", encoding="utf-8") as f:
            json.dump(per_query_results, f, indent=2)
        log().info(f"Per-query search results saved to {detailed_path}")

    log().info("Baseline evaluation complete.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run baseline search evaluation")
    parser.add_argument("--queries", type=str, required=True, help="Path to query JSON file")
    parser.add_argument("--k", type=int, default=10, help="Metric @k")
    parser.add_argument("--top_k_search", type=int, default=20, help="Number of results per query")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries evaluated")
    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["dense", "sparse", "hybrid"],
        help="Search mode to evaluate"
    )
    parser.add_argument("--save_per_query", action="store_true", help="Save full per-query results")
    parser.add_argument("--no_progress", action="store_true", help="Disable progress logging")
    args = parser.parse_args()

    run_baseline(
        args.queries,
        k=args.k,
        top_k_search=args.top_k_search,
        limit=args.limit,
        mode=args.mode,
        save_per_query=args.save_per_query,
        log_progress=not args.no_progress
    )
