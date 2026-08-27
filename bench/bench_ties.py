"""Results that reorder between two identical queries, and the one-line fix.

The bug this measures took two days to find and about four characters to fix.
Users reported that reloading a search page sometimes reshuffled the first row
of images. Not different images: the same images, in a different order, for the
same query, with the cache off. Nothing upstream was random. The embedding was
deterministic, the index was static, the fusion was pure arithmetic.

What was actually happening: the vector store returns cosine scores, the API
rounds them for the wire, and a large contrastive image encoder puts its whole
top 200 inside a couple of hundredths of cosine. Round that to three decimals
and you have a few dozen distinct scores shared between two hundred documents.
Documents with the same score came back in whatever order the index segments
answered in, which varies. Ranking them with a plain enumerate turned that
arbitrary order into distinct ranks, distinct ranks into distinct RRF
contributions, and a tie nobody could see into a visible reorder.

Competition ranking gives every document in a tied group the same rank, so the
fused score no longer depends on emission order at all, and the final ordering
is broken by document id rather than by luck. This measures both policies
against the same lists shuffled two ways, at four rounding precisions.

    python bench/bench_ties.py
"""

from __future__ import annotations

import random
from statistics import fmean

from harness import collection, write_csv
from rankfusion import COMPETITION, ORDINAL, Run, fuse, top_k_overlap
from simulate import HYBRID, Scenario, shuffle_ties, tie_stats

PRECISIONS = [None, 4, 3, 2]
DEPTH = 200
AT = 10


def _fused(query, policy: str, rng: random.Random, depth: int = DEPTH):
    prepared = {
        name: Run.from_scores(name, shuffle_ties(pairs, rng), tie=policy)
        for name, pairs in query.scored.items()
    }
    return fuse(prepared, depth=depth, top_k=AT).ranked


def main() -> None:
    rows = []
    for precision in PRECISIONS:
        scenario = Scenario(
            retrievers=HYBRID.retrievers,
            pool=HYBRID.pool,
            relevant=HYBRID.relevant,
            fetch=HYBRID.fetch,
            score_rho=HYBRID.score_rho,
            blind_rho=HYBRID.blind_rho,
            quantize=precision,
        )
        queries = collection(200, scenario)

        groups = {name: [] for name in queries[0].scored}
        for query in queries:
            for name, pairs in query.scored.items():
                _, distinct, largest = tie_stats(pairs[:DEPTH])
                groups[name].append((distinct, largest))

        for policy in (ORDINAL, COMPETITION):
            order_changed = 0
            set_changed = 0
            overlaps = []
            left_rng = random.Random(11)
            right_rng = random.Random(97)
            for query in queries:
                left = _fused(query, policy, left_rng)
                right = _fused(query, policy, right_rng)
                order_changed += left != right
                set_changed += set(left) != set(right)
                overlaps.append(top_k_overlap(left, right, AT))
            n = len(queries)
            row = {
                "round_to": "none" if precision is None else precision,
                "tie": policy,
            }
            for name in sorted(groups):
                row[f"{name}_distinct@{DEPTH}"] = round(fmean(d for d, _ in groups[name]), 1)
                row[f"{name}_largest_tie"] = round(fmean(g for _, g in groups[name]), 1)
            row[f"top{AT}_order_changed_%"] = round(100 * order_changed / n, 1)
            row[f"top{AT}_set_changed_%"] = round(100 * set_changed / n, 1)
            row[f"mean_jaccard@{AT}"] = round(fmean(overlaps), 4)
            rows.append(row)

    write_csv("tie_stability.csv", rows)


if __name__ == "__main__":
    main()
