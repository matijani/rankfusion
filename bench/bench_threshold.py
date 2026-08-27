"""Why an absolute score cut-off is a trap, and what normalising costs you.

Somewhere in every search stack there is a line that drops results below a
score, because returning forty bad matches for a query with no good ones looks
worse than returning three. That threshold gets tuned once, by hand, against
one configuration.

Raw RRF scores have a ceiling of ``sum(weights) / (k + 1)``. Change k from 60 to
20 and every score triples; change the weights and they move again; lose a
retriever and they fall by that retriever's share. The threshold does not move
with them. What you tuned as "drop the obviously irrelevant tail" quietly
becomes "drop everything" or "drop nothing", and it happens on the day you were
changing something else, so that is what you go and debug.

This measures how many results per query survive one fixed threshold as the
configuration moves underneath it, with and without normalisation.

    python bench/bench_threshold.py
"""

from __future__ import annotations

from statistics import fmean

from harness import collection, runs, write_csv
from rankfusion import fuse

#: Both thresholds are tuned once, at k=60 with equal weights and both
#: retrievers healthy, to keep roughly the top 10 results per query. Then they
#: are held fixed while everything else changes, exactly as they are in a
#: config file nobody revisits.
TARGET_KEPT = 10

CONFIGS = [
    ("k=60 w=1,1 (tuned here)", {"k": 60}, None, ()),
    ("k=20 w=1,1", {"k": 20}, None, ()),
    ("k=200 w=1,1", {"k": 200}, None, ()),
    ("k=60 w=.8,.2", {"k": 60}, {"visual": 0.8, "lexical": 0.2}, ()),
    ("k=60 w=.8,.2 lexical down", {"k": 60}, {"visual": 0.8, "lexical": 0.2}, ("lexical",)),
    ("k=60 w=1,1 lexical down", {"k": 60}, None, ("lexical",)),
]


def _kept(queries, kwargs, weights, drop, normalize, cut):
    counts = []
    for query in queries:
        prepared = {n: r for n, r in runs(query).items() if n not in drop}
        fused = fuse(
            prepared,
            depth=200,
            normalize=normalize,
            weights=weights,
            on_missing="skip",
            **kwargs,
        )
        counts.append(sum(1 for _, score in fused.top(len(fused)) if score >= cut))
    return fmean(counts)


def _calibrate(queries, normalize):
    """Find the cut that keeps TARGET_KEPT results per query at the base config."""
    tenth = []
    for query in queries:
        fused = fuse(runs(query), k=60, depth=200, normalize=normalize)
        top = fused.top(TARGET_KEPT)
        tenth.append(top[-1][1] if len(top) == TARGET_KEPT else 0.0)
    return fmean(tenth)


def main() -> None:
    queries = collection(200)
    raw_cut = _calibrate(queries, normalize=False)
    normalized_cut = _calibrate(queries, normalize=True)
    print(f"tuned cuts: raw={raw_cut:.6f} normalized={normalized_cut:.6f}")

    rows = []
    for label, kwargs, weights, drop in CONFIGS:
        rows.append(
            {
                "config": label,
                "kept_raw_cut": round(_kept(queries, kwargs, weights, drop, False, raw_cut), 1),
                "kept_normalized_cut": round(
                    _kept(queries, kwargs, weights, drop, True, normalized_cut), 1
                ),
            }
        )
    write_csv("threshold_drift.csv", rows)


if __name__ == "__main__":
    main()
