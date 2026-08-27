"""What the RRF k constant actually does to recall, and how it fights the weights.

Everyone uses 60. It comes from one line of one 2009 paper, tuned on TREC runs
from systems that no longer exist, and it gets copied into hybrid vector search
stacks where the candidate lists are two hundred deep instead of a thousand and
the retrievers disagree for completely different reasons.

k controls how fast a document's contribution decays with rank. Small k makes
rank 1 worth much more than rank 5, so one confident retriever can carry a
document on its own; large k flattens the curve until fusion approaches counting
how many lists a document turned up in at all. That is why k and the weights are
swept together: raising k is a second, quieter way of giving the weaker
retriever a bigger say, and if you tune them separately you will chase your own
tail.

    python bench/bench_k.py
"""

from __future__ import annotations

from harness import collection, evaluate, paired_delta, runs, single, write_csv
from rankfusion import fuse

K_VALUES = [0, 1, 2, 5, 10, 20, 40, 60, 100, 200, 500, 1000]
WEIGHTINGS = [
    ("w=1,1", None),
    ("w=.8,.2", {"visual": 0.8, "lexical": 0.2}),
    ("w=.5,.5", {"visual": 0.5, "lexical": 0.5}),
]


def main() -> None:
    queries = collection(500)
    rows = []
    for name in sorted(queries[0].scored):
        rows.append({"config": f"{name} alone", "k": "-", **single(queries, name)})

    for label, weights in WEIGHTINGS:
        for k in K_VALUES:
            scores = evaluate(
                queries,
                lambda q, k=k, w=weights: fuse(
                    runs(q), k=k, weights=w, depth=200, top_k=10
                ).ranked,
            )
            rows.append({"config": f"rrf {label}", "k": k, **scores})

    write_csv("k_sweep.csv", rows)

    # The comparisons the sweep is really about, done properly: paired,
    # query by query, against the stronger retriever on its own.
    def alone(query):
        return [doc for doc, _ in query.scored["visual"]]

    def rrf(k, weights):
        return lambda q: fuse(runs(q), k=k, weights=weights, depth=200, top_k=10).ranked

    comparisons = [
        ("rrf w=1,1 k=60 vs visual alone", rrf(60, None), alone),
        ("rrf w=1,1 k=20 vs visual alone", rrf(20, None), alone),
        ("rrf w=.8,.2 k=60 vs visual alone", rrf(60, WEIGHTINGS[1][1]), alone),
        ("rrf w=.8,.2 k=60 vs rrf w=1,1 k=60", rrf(60, WEIGHTINGS[1][1]), rrf(60, None)),
    ]
    paired = [
        {"comparison": label, **paired_delta(queries, ranker, baseline)}
        for label, ranker, baseline in comparisons
    ]
    write_csv("k_sweep_paired.csv", paired)


if __name__ == "__main__":
    main()
