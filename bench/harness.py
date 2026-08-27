"""Shared plumbing for the benchmarks: build a collection, score a ranking, write a CSV."""

from __future__ import annotations

import csv
import sys
import time
from math import sqrt
from pathlib import Path
from statistics import pstdev

from rankfusion import COMPETITION, Run, ndcg_at_k, recall_at_k, reciprocal_rank

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simulate import HYBRID, Query, Scenario, generate  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def collection(n_queries: int = 300, scenario: Scenario = HYBRID) -> list:
    started = time.perf_counter()
    queries = list(generate(scenario, n_queries))
    elapsed = time.perf_counter() - started
    print(
        f"simulated {len(queries)} queries x {scenario.pool} docs x "
        f"{len(scenario.retrievers)} retrievers in {elapsed:.1f}s",
        file=sys.stderr,
    )
    return queries


def runs(query: Query, tie: str = COMPETITION) -> dict:
    """The query's retriever output as `Run` objects, ranked under ``tie``."""
    return {
        name: Run.from_scores(name, pairs, tie=tie)
        for name, pairs in query.scored.items()
    }


def evaluate(queries: list, rank: callable, at: int = 10) -> dict:
    """Mean recall, nDCG and MRR of ``rank(query) -> list of doc ids``.

    The ``se`` column is the standard error of the recall mean, and it is here
    because without it every one of these tables invites you to read a
    difference in the third decimal as a result. Two configurations less than
    two standard errors apart are the same configuration.
    """
    recalls, ndcgs, rrs = [], [], []
    for query in queries:
        ranked = rank(query)
        qrels = dict.fromkeys(query.relevant, 1)
        recalls.append(recall_at_k(ranked, query.relevant, at))
        ndcgs.append(ndcg_at_k(ranked, qrels, at))
        rrs.append(reciprocal_rank(ranked, query.relevant))
    n = len(queries)
    return {
        f"recall@{at}": round(sum(recalls) / n, 4),
        "se": round(pstdev(recalls) / sqrt(n), 4),
        f"ndcg@{at}": round(sum(ndcgs) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
    }


def paired_delta(queries: list, rank_a: callable, rank_b: callable, at: int = 10) -> dict:
    """Difference in recall between two rankers, measured query by query.

    The right comparison when both rankers see the same queries, and it is much
    sharper than subtracting two independent means: the query-to-query variance
    that dominates the ``se`` column cancels, because a query that is hard for
    one ranker is hard for the other. Comparing two configurations by whether
    their unpaired error bars overlap throws that away and will tell you a real
    difference is noise.
    """
    deltas = []
    for query in queries:
        left = recall_at_k(rank_a(query), query.relevant, at)
        right = recall_at_k(rank_b(query), query.relevant, at)
        deltas.append(left - right)
    n = len(deltas)
    mean = sum(deltas) / n
    se = pstdev(deltas) / sqrt(n)
    return {
        "delta": round(mean, 4),
        "paired_se": round(se, 4),
        "sigmas": round(abs(mean) / se, 1) if se else float("inf"),
        "changed_queries": sum(1 for d in deltas if d != 0),
    }


def single(queries: list, name: str, at: int = 10) -> dict:
    """Baseline: one retriever on its own."""
    return evaluate(queries, lambda q: [doc for doc, _ in q.scored[name]], at=at)


def write_csv(filename: str, rows: list) -> Path:
    """Write rows (list of dicts, uniform keys) to ``bench/results/`` and echo them."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / filename
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labelled = [*rows, {key: key for key in rows[0]}]
    widths = [max(len(str(row[key])) for row in labelled) for key in rows[0]]
    header = "  ".join(key.ljust(w) for key, w in zip(rows[0], widths, strict=True))
    print(header)
    print("-" * len(header))
    for row in rows:
        print("  ".join(str(value).ljust(w) for value, w in zip(row.values(), widths, strict=True)))
    print(f"\nwrote {path}")
    return path


__all__ = [
    "HYBRID",
    "Query",
    "Scenario",
    "collection",
    "evaluate",
    "generate",
    "paired_delta",
    "runs",
    "single",
    "write_csv",
]
