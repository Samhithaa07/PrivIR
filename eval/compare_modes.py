# eval/compare_modes.py
from __future__ import annotations
import argparse
import time
from pathlib import Path
from typing import List, Dict, Optional
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from src.search import SearchEngine
from src.utils import load_config, get_logger, timed
from eval.run_eval import load_queries, _evaluate_query, save_metrics_csv

log = get_logger()
SEARCH_MODES = ["dense", "sparse", "hybrid"]

def evaluate_mode_with_global_bar(
    se: SearchEngine,
    queries: List[Dict],
    mode: str,
    k: int,
    top_k_search: Optional[int],
    retries: int,
    max_workers: int,
    global_bar: tqdm
) -> Dict:
    """Evaluate all queries for a single search mode using a shared global progress bar."""
    metrics_list: List[Dict] = []

    def _wrapper(q):
        result = _evaluate_query(se, q, mode, k, top_k_search, retries)
        global_bar.update(1)
        return result

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        metrics_list = list(executor.map(_wrapper, queries))

    metrics_array = pd.DataFrame(metrics_list)
    n = len(metrics_list)
    avg_recall = metrics_array["recall"].mean()
    avg_precision = metrics_array["precision"].mean()
    avg_mrr = metrics_array["mrr"].mean()
    avg_f1 = metrics_array["f1"].mean()
    coverage = metrics_array["hit"].mean()
    avg_latency = metrics_array["latency"].mean()
    p50_latency = np.percentile(metrics_array["latency"], 50)
    p95_latency = np.percentile(metrics_array["latency"], 95)

    return {
        "mode": mode,
        "metrics_list": metrics_list,
        "summary": {
            "mode": mode,
            "queries_evaluated": n,
            "avg_recall": avg_recall,
            "avg_precision": avg_precision,
            "avg_mrr": avg_mrr,
            "avg_f1": avg_f1,
            "coverage": coverage,
            "avg_latency": avg_latency,
            "p50_latency": p50_latency,
            "p95_latency": p95_latency
        }
    }

@timed("Mode comparison run")
def compare_modes(
    queries_path: str,
    k: int = 10,
    top_k_search: Optional[int] = None,
    limit: Optional[int] = None,
    max_workers: int = 4,
    retries: int = 2,
    verbose: bool = False
):
    """Run all search modes in parallel on the same query set and compare metrics with a global progress bar."""
    cfg = load_config()
    se = SearchEngine()
    queries = load_queries(queries_path, limit)
    out_dir = Path(cfg.get("artifacts", {}).get("results", "artifacts/results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    results_summary: List[Dict] = []
    total_queries = len(queries) * len(SEARCH_MODES)

    with tqdm(total=total_queries, desc="Total Progress", ncols=100) as global_bar:
        for mode in SEARCH_MODES:
            if verbose:
                log().info(f"Evaluating mode: {mode}")

            res = evaluate_mode_with_global_bar(se, queries, mode, k, top_k_search, retries, max_workers, global_bar)
            metrics_list = res["metrics_list"]
            summary = res["summary"]
            results_summary.append(summary)

            # Save detailed CSV per mode
            save_metrics_csv(metrics_list, out_dir, summary["mode"])

            if verbose:
                log().info(
                    f"Mode {summary['mode']} summary: Recall={summary['avg_recall']:.4f}, "
                    f"Precision={summary['avg_precision']:.4f}, MRR={summary['avg_mrr']:.4f}, "
                    f"F1={summary['avg_f1']:.4f}, Coverage={summary['coverage']:.4f}, "
                    f"Latency p50={summary['p50_latency']:.4f}s, p95={summary['p95_latency']:.4f}s"
                )

    # Save summary CSV
    timestamp = int(time.time())
    summary_path = out_dir / f"comparison_summary_{timestamp}.csv"
    pd.DataFrame(results_summary).to_csv(summary_path, index=False)
    log().info(f"Comparison summary saved to {summary_path}")

    # Print summary table
    print("\n=== Search Mode Comparison ===")
    df_summary = pd.DataFrame(results_summary)
    try:
        print(df_summary[[
            "mode", "avg_recall", "avg_precision", "avg_mrr", "avg_f1", 
            "coverage", "avg_latency", "p50_latency", "p95_latency"
        ]].to_markdown(index=False))
    except Exception:
        print(df_summary[[
            "mode", "avg_recall", "avg_precision", "avg_mrr", "avg_f1", 
            "coverage", "avg_latency", "p50_latency", "p95_latency"
        ]])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare search modes on a query set")
    parser.add_argument("--queries", type=str, required=True, help="Path to query JSON file")
    parser.add_argument("--k", type=int, default=10, help="Metric @k")
    parser.add_argument("--top_k_search", type=int, default=20, help="Number of results to retrieve per query")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of queries evaluated")
    parser.add_argument("--max_workers", type=int, default=4, help="Number of threads per mode for concurrent evaluation")
    parser.add_argument("--retries", type=int, default=2, help="Number of retries per query on failure")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    compare_modes(
        queries_path=args.queries,
        k=args.k,
        top_k_search=args.top_k_search,
        limit=args.limit,
        max_workers=args.max_workers,
        retries=args.retries,
        verbose=args.verbose
    )
