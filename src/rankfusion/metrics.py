"""The four measurements the benchmarks in this repository are built on.

Deliberately small and deliberately dependency free. If you already run
``trec_eval`` use that instead; `to_trec_lines` on a `FusedRun` exists so you
can. These are here so the numbers in the README can be reproduced by cloning
the repository and running one command, with nothing to install.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Fraction of the relevant set that appears in the first ``k`` results.

    Returns 0.0 when nothing is relevant, which is the useful answer in a sweep:
    a query with no judgements should not silently count as a perfect score and
    drag the mean up. Filter those queries out before averaging if you care.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    relevant = set(relevant)
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str]) -> float:
    """1/rank of the first relevant result, 0.0 if there is none."""
    relevant = set(relevant)
    for position, doc_id in enumerate(ranked, 1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked: Sequence[str], qrels: Mapping[str, float], k: int) -> float:
    """Graded nDCG with the standard ``2**gain - 1`` numerator.

    Unjudged documents count as gain 0. That is the convention and it is also a
    lie whenever your judgements are shallow: a fusion that surfaces good
    unjudged documents is punished for it. Worth remembering before reading two
    decimal places into any nDCG delta, including the ones in this repository.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if not qrels:
        return 0.0
    gained = sum(
        (2 ** qrels.get(doc_id, 0) - 1) / math.log2(position + 1)
        for position, doc_id in enumerate(ranked[:k], 1)
    )
    ideal_gains = sorted(qrels.values(), reverse=True)[:k]
    ideal = sum(
        (2**gain - 1) / math.log2(position + 1)
        for position, gain in enumerate(ideal_gains, 1)
    )
    if ideal == 0:
        return 0.0
    return gained / ideal


def top_k_overlap(left: Sequence[str], right: Sequence[str], k: int) -> float:
    """Jaccard overlap of two result sets at depth ``k``.

    Set overlap, not order. Two rankings can score 1.0 here and still show the
    user a different first result, so the tie benchmark checks order separately.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    a, b = set(left[:k]), set(right[:k])
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
