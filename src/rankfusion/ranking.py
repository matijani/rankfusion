"""Ranked lists, and the one decision everybody gets wrong: ties.

A retriever hands you scores. Fusion needs ranks. Converting one to the other
looks like a two-line `sorted()` call, and for most of a corpus it is. The
trouble starts when two documents come back with the same score, because then
the position a document lands in is decided by whatever order the upstream
engine happened to emit its results, and that order is not a promise anybody
made you. Under an HNSW index served from several segments it is not even
stable between two identical queries.

So a tie in score becomes a difference in rank, a difference in rank becomes a
different fused score, and a user watching a results page sees it reorder under
them for no reason. `ranks_from_scores` defaults to competition ranking, where
documents with equal scores share the best rank of their group, which makes the
fused score independent of emission order. `bench/bench_ties.py` measures what
the other choice costs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

COMPETITION = "competition"
ORDINAL = "ordinal"
TIE_POLICIES = (COMPETITION, ORDINAL)


class FusionError(ValueError):
    """Anything this package refuses to do.

    A subclass of ValueError so callers that already guard against bad input do
    not have to learn a new exception, but distinct enough to catch on its own
    in a batch job that should skip a query rather than die.
    """


def ranks_from_scores(
    scored: Iterable[tuple[str, float]],
    *,
    tie: str = COMPETITION,
    depth: int | None = None,
) -> dict:
    """Map ``(doc_id, score)`` pairs to 1-based ranks.

    With ``tie="competition"`` documents sharing a score share the rank of the
    first of their group, so the result does not depend on the order the pairs
    arrived in. With ``tie="ordinal"`` every document gets a distinct rank and
    the input order decides who wins a tie; that is the behaviour of a plain
    ``enumerate`` over a sorted list, and it is reproducible only if the caller
    upstream is.

    Duplicate ids keep their best rank. Sharded retrievers emit duplicates more
    often than their documentation admits.

    ``depth`` stops after that many distinct ids. Note that it can cut through
    the middle of a tied group, which is unavoidable: something has to be
    dropped, and no ordering within the group is more correct than another.
    """
    if tie not in TIE_POLICIES:
        raise FusionError(f"unknown tie policy {tie!r}, expected one of {TIE_POLICIES}")
    if depth is not None and depth < 1:
        raise FusionError(f"depth must be at least 1, got {depth}")

    ordered = sorted(scored, key=lambda pair: -pair[1])
    ranks: dict = {}
    group_rank = 0
    previous: float | None = None
    for position, (doc_id, score) in enumerate(ordered, 1):
        if tie == ORDINAL or previous is None or score != previous:
            group_rank = position
        previous = score
        if doc_id in ranks:
            continue
        ranks[doc_id] = group_rank
        if depth is not None and len(ranks) >= depth:
            break
    return ranks


@dataclass(frozen=True)
class Run:
    """One retriever's answer to one query, as ``doc_id -> rank``.

    Ranks rather than positions, because after competition ranking the two are
    not the same thing and fusion cares about the rank.
    """

    name: str
    ranks: Mapping[str, int]

    @classmethod
    def from_ranking(
        cls, name: str, doc_ids: Iterable[str], *, depth: int | None = None
    ) -> Run:
        """Build from an already ordered list of ids.

        Consumes at most ``depth`` distinct ids from ``doc_ids``, which is why
        it takes an iterable and not a sequence: pointing it at a generator
        reading a 10-million-line run file reads only as far as it needs to.
        """
        if depth is not None and depth < 1:
            raise FusionError(f"depth must be at least 1, got {depth}")
        ranks: dict = {}
        for doc_id in doc_ids:
            if doc_id in ranks:
                continue
            ranks[doc_id] = len(ranks) + 1
            if depth is not None and len(ranks) >= depth:
                break
        return cls(name=name, ranks=ranks)

    @classmethod
    def from_scores(
        cls,
        name: str,
        scored: Iterable[tuple[str, float]],
        *,
        tie: str = COMPETITION,
        depth: int | None = None,
    ) -> Run:
        """Build from ``(doc_id, score)`` pairs. See `ranks_from_scores`."""
        return cls(name=name, ranks=ranks_from_scores(scored, tie=tie, depth=depth))

    def __len__(self) -> int:
        return len(self.ranks)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self.ranks

    def rank(self, doc_id: str) -> int | None:
        """Rank of ``doc_id``, or None if this retriever never saw it."""
        return self.ranks.get(doc_id)

    def truncate(self, depth: int) -> Run:
        """Drop everything ranked worse than ``depth``."""
        if depth < 1:
            raise FusionError(f"depth must be at least 1, got {depth}")
        if not self.ranks:
            return self
        return Run(
            name=self.name,
            ranks={d: r for d, r in self.ranks.items() if r <= depth},
        )

    def doc_ids(self) -> Sequence[str]:
        """Ids best rank first, ties broken by id so the order is reproducible."""
        return [d for d, _ in sorted(self.ranks.items(), key=lambda item: (item[1], item[0]))]
