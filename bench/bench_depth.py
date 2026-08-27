"""How much recall you lose by truncating each list before fusing.

This is the parameter that decides what your search costs. Fetching 1000
candidates per retriever instead of 100 is ten times the payload off the vector
store and ten times the fusion work, on every query, for a gain that nobody in
the room has ever measured. Here is the curve.

It also answers the question the other way round: at fixed depth, does raising
k buy back what truncation took? Both parameters are swept together because
they interact — deep lists need a larger k to stop the tail from voting, and a
small k makes truncation nearly free.

    python bench/bench_depth.py
"""

from __future__ import annotations

from harness import collection, evaluate, paired_delta, runs, single, write_csv
from rankfusion import fuse

DEPTHS = [10, 20, 50, 100, 200, 500, 1000]
KS = [20, 60, 200]
#: The weighting the k sweep settled on. Sweeping depth at a badly weighted
#: configuration measures the weighting, not the depth.
WEIGHTS = {"visual": 0.8, "lexical": 0.2}


def main() -> None:
    queries = collection(500)
    rows = []
    for name in sorted(queries[0].scored):
        rows.append({"config": f"{name} alone", "depth": "-", "k": "-", **single(queries, name)})

    for k in KS:
        for depth in DEPTHS:
            scores = evaluate(
                queries,
                lambda q, k=k, d=depth: fuse(
                    runs(q), k=k, depth=d, top_k=10, weights=WEIGHTS
                ).ranked,
            )
            rows.append({"config": "rrf", "depth": depth, "k": k, **scores})

    write_csv("depth_sweep.csv", rows)

    # The decision this benchmark exists to settle, tested query by query:
    # is fetching deeper worth the payload?
    def at_depth(k, depth):
        return lambda q: fuse(runs(q), k=k, depth=depth, top_k=10, weights=WEIGHTS).ranked

    comparisons = [
        ("depth 1000 vs 200, k=60", at_depth(60, 1000), at_depth(60, 200)),
        ("depth 200 vs 50, k=60", at_depth(60, 200), at_depth(60, 50)),
        ("depth 50 vs 10, k=60", at_depth(60, 50), at_depth(60, 10)),
        ("depth 1000 vs 200, k=20", at_depth(20, 1000), at_depth(20, 200)),
    ]
    write_csv(
        "depth_paired.csv",
        [
            {"comparison": label, **paired_delta(queries, deeper, shallower)}
            for label, deeper, shallower in comparisons
        ],
    )


if __name__ == "__main__":
    main()
