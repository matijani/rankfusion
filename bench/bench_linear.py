"""The thing I tried before RRF, and the two ways it fell over.

Adding rescaled scores together is the obvious approach and it has a real
advantage: it keeps the magnitude of a match, so a retriever that is certain can
say so, where RRF only ever hears "you put it first". I ran it in production. It
works until it does not, and the ways it stops working are both invisible in an
offline evaluation of the average case.

The first is that min and max are order statistics of a sample. They are
estimated per query from whatever came back, so one unusually strong document
compresses everything else towards zero and effectively deletes that retriever's
opinion for that query. The ``outlier_jaccard`` column injects exactly one such
document and reports how much of the top 10 survives it. RRF scores that column
1.0 by construction, because a monotone change to one score cannot change any
rank; that is the whole trade, and seeing the alternative's number next to it is
the point.

The second is subtler and it is the reason I stopped: an absent document scores
zero after min-max, and zero is the score of the worst candidate that was
returned, not the score of "we did not look". A document one retriever loves and
the other never fetched gets punished with the other's floor. RRF has the same
structural problem and bounds it, because the contribution it misses is at most
``w/(k+depth)`` and k is a knob.

    python bench/bench_linear.py
"""

from __future__ import annotations

from statistics import fmean

from harness import collection, evaluate, paired_delta, single, write_csv
from rankfusion import Run, fuse, linear_fuse, top_k_overlap

WEIGHTS = {"visual": 0.8, "lexical": 0.2}
DEPTH = 200
AT = 10


def _outlier(scored: dict, factor: float = 3.0) -> dict:
    """Give one document in the visual list a score far above the rest.

    Not a contrived case. It is what a near duplicate of the query image looks
    like, and every stock library is full of near duplicates.
    """
    out = {}
    for name, pairs in scored.items():
        if name != "visual":
            out[name] = pairs
            continue
        top_doc, top_score = pairs[0]
        spread = top_score - pairs[-1][1]
        out[name] = [(top_doc, top_score + factor * spread), *pairs[1:]]
    return out


def _rrf(scored: dict) -> list:
    prepared = {name: Run.from_scores(name, pairs[:DEPTH]) for name, pairs in scored.items()}
    return fuse(prepared, k=60, top_k=AT, weights=WEIGHTS).ranked


def _linear(method: str):
    def rank(scored: dict) -> list:
        trimmed = {name: pairs[:DEPTH] for name, pairs in scored.items()}
        return linear_fuse(trimmed, weights=WEIGHTS, method=method, top_k=AT).ranked

    return rank


CANDIDATES = [
    ("rrf k=60", _rrf),
    ("linear minmax", _linear("minmax")),
    ("linear zscore", _linear("zscore")),
    ("linear raw", _linear("raw")),
]


def main() -> None:
    queries = collection(500)
    rows = []
    for name in sorted(queries[0].scored):
        rows.append(
            {"method": f"{name} alone", **single(queries, name, at=AT), "outlier_jaccard@10": "-"}
        )

    for label, rank in CANDIDATES:
        scores = evaluate(queries, lambda q, r=rank: r(q.scored), at=AT)
        overlaps = [
            top_k_overlap(rank(query.scored), rank(_outlier(query.scored)), AT)
            for query in queries
        ]
        rows.append(
            {"method": label, **scores, "outlier_jaccard@10": round(fmean(overlaps), 4)}
        )

    write_csv("fusion_methods.csv", rows)

    # Paired, because the average-case gap between rrf and min-max is small
    # enough that unpaired error bars cannot resolve it either way.
    write_csv(
        "fusion_methods_paired.csv",
        [
            {
                "comparison": f"rrf k=60 vs {label}",
                **paired_delta(
                    queries,
                    lambda q: _rrf(q.scored),
                    lambda q, r=rank: r(q.scored),
                    at=AT,
                ),
            }
            for label, rank in CANDIDATES[1:]
        ],
    )


if __name__ == "__main__":
    main()
