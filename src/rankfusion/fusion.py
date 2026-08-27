"""Reciprocal rank fusion, and the arithmetic nobody writes down.

The formula is four symbols long::

    score(d) = sum over retrievers i of  w_i / (k + rank_i(d))

Every property that bites in production follows from it, and none of them are
in the paper everybody cites for ``k=60``:

* The score has a ceiling of ``sum(w) / (k + 1)``, reached by a document that
  is rank 1 everywhere. So an absolute cut-off like ``min_score=0.02`` means a
  different thing for every ``k`` and every weight vector you try. Divide by
  the ceiling and the threshold survives retuning; that is what
  ``normalize=True`` does, and it is on by default.
* The score has no floor that is independent of how deep you fetched. A
  document at rank 200 of one list contributes ``w/(k+200)``, which is small
  but not zero, and there are a lot of those. Truncating each list to ``depth``
  before fusing is not an optimisation, it is part of the definition of the
  ranking you are shipping. ``bench/bench_depth.py`` puts a number on the recall
  you trade for it.
* If one retriever fails and you simply drop it, every surviving score falls by
  that retriever's share of the weight. With 0.8/0.2 weights and the light
  retriever gone, an unnormalised threshold silently becomes 25% stricter, on
  the day you can least afford it. Normalised, dropping a retriever and
  renormalising the remaining weights give exactly the same ranking and the
  same scale, so the failure mode disappears rather than being handled.
"""

from __future__ import annotations

import heapq
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .ranking import COMPETITION, FusionError, Run

DEFAULT_K = 60

RAISE = "raise"
SKIP = "skip"
ON_MISSING = (RAISE, SKIP)

MINMAX = "minmax"
ZSCORE = "zscore"
RAW = "raw"
LINEAR_METHODS = (MINMAX, ZSCORE, RAW)

RunLike = Run | Iterable[str]
RunInput = Sequence[Run] | Mapping[str, RunLike]


@dataclass
class FusedRun:
    """The result of a fusion, plus enough context to explain any row of it."""

    scores: dict
    ranked: list
    method: str
    weights: dict
    k: int | None = None
    normalized: bool = False
    runs: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ranked)

    def __iter__(self):
        return iter(self.ranked)

    def top(self, n: int) -> list:
        """The first ``n`` rows as ``(doc_id, score)``."""
        return [(doc_id, self.scores[doc_id]) for doc_id in self.ranked[:n]]

    def contributions(self, doc_id: str) -> dict:
        """How much each retriever put into one document's score.

        Retrievers that never returned the document appear with 0.0 rather than
        being left out, because "bge never saw it" and "bge is not in this
        fusion" are different bugs and you want to tell them apart at 3am.
        """
        out: dict = {}
        for name, run in self.runs.items():
            rank = run.rank(doc_id)
            weight = self.weights.get(name, 0.0)
            if rank is None or weight == 0.0:
                out[name] = 0.0
            elif self.k is not None:
                out[name] = weight / (self.k + rank)
            else:
                out[name] = float("nan")
        if self.normalized and self.k is not None:
            ceiling = _ceiling(self.weights, self.k)
            out = {name: value / ceiling for name, value in out.items()}
        return out

    def explain(self, doc_id: str) -> str:
        """One line saying why a document sits where it does.

        A document can carry a score and still be absent from ``ranked``, when
        ``top_k`` cut the list below it. Those are the interesting ones to ask
        about, so they get an answer rather than an IndexError.
        """
        score = self.scores.get(doc_id)
        if score is None:
            return f"{doc_id}: not in the fused result"
        if doc_id in set(self.ranked):
            where = f"fused #{self.ranked.index(doc_id) + 1}"
        else:
            where = "scored but below the top_k cut"
        parts = []
        for name, run in self.runs.items():
            rank = run.rank(doc_id)
            parts.append(f"{name}={'-' if rank is None else rank}")
        return f"{doc_id}: {where} score={score:.6f} ranks({', '.join(parts)})"

    def to_trec_lines(self, query_id: str, tag: str = "rankfusion") -> Iterable[str]:
        """Render as TREC run lines, ready for trec_eval or a diff."""
        for position, doc_id in enumerate(self.ranked, 1):
            yield f"{query_id} Q0 {doc_id} {position} {self.scores[doc_id]:.6f} {tag}"


def _ceiling(weights: Mapping[str, float], k: int) -> float:
    total = sum(weights.values())
    if total <= 0:
        raise FusionError("weights sum to zero, there is nothing to fuse")
    return total / (k + 1)


def _prepare(
    runs: RunInput, *, depth: int | None, tie: str
) -> dict:
    """Normalise the several shapes callers pass into ``name -> Run``."""
    prepared: dict = {}
    if isinstance(runs, Mapping):
        items = list(runs.items())
    else:
        items = []
        for run in runs:
            if not isinstance(run, Run):
                raise FusionError(
                    "a sequence of runs must contain Run objects; pass a mapping "
                    "of name -> ids if you have bare lists"
                )
            items.append((run.name, run))

    for name, value in items:
        if name in prepared:
            raise FusionError(f"duplicate run name {name!r}")
        if isinstance(value, Run):
            run = value if depth is None else value.truncate(depth)
            run = Run(name=name, ranks=run.ranks)
        else:
            run = Run.from_ranking(name, value, depth=depth)
        if not run.ranks:
            raise FusionError(f"run {name!r} is empty")
        prepared[name] = run
    if not prepared:
        raise FusionError("no runs to fuse")
    if tie not in (COMPETITION, "ordinal"):
        raise FusionError(f"unknown tie policy {tie!r}")
    return prepared


def _resolve_weights(
    prepared: Mapping[str, Run],
    weights: Mapping[str, float] | None,
    on_missing: str,
) -> dict:
    if on_missing not in ON_MISSING:
        raise FusionError(f"on_missing must be one of {ON_MISSING}, got {on_missing!r}")
    if weights is None:
        return dict.fromkeys(prepared, 1.0)

    unknown = [n for n in prepared if n not in weights]
    if unknown:
        raise FusionError(
            "no weight given for " + ", ".join(sorted(unknown))
            + "; list every run explicitly rather than letting one default to 1.0"
        )
    absent = [n for n in weights if n not in prepared]
    if absent and on_missing == RAISE:
        raise FusionError(
            "weights name runs that are not here: " + ", ".join(sorted(absent))
            + "; pass on_missing='skip' if a retriever is allowed to fail"
        )
    resolved = {}
    for name in prepared:
        weight = float(weights[name])
        if weight < 0:
            raise FusionError(f"negative weight for {name!r}")
        resolved[name] = weight
    if sum(resolved.values()) <= 0:
        raise FusionError("weights sum to zero, there is nothing to fuse")
    return resolved


def _order(scores: Mapping[str, float], top_k: int | None) -> list:
    """Best first, ties broken by id.

    The id tie-break is not cosmetic. Fused scores collide constantly once two
    lists agree on a rank, and without a deterministic second key the output
    order depends on dict insertion order, which depends on which retriever
    answered first.
    """
    if top_k is not None and top_k < len(scores):
        picked = heapq.nsmallest(
            top_k, scores.items(), key=lambda item: (-item[1], item[0])
        )
        return [doc_id for doc_id, _ in picked]
    return [
        doc_id
        for doc_id, _ in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    ]


def fuse(
    runs: RunInput,
    *,
    k: int = DEFAULT_K,
    weights: Mapping[str, float] | None = None,
    depth: int | None = None,
    top_k: int | None = None,
    normalize: bool = True,
    min_score: float = 0.0,
    tie: str = COMPETITION,
    on_missing: str = RAISE,
) -> FusedRun:
    """Fuse ranked lists with weighted RRF.

    ``runs`` is either a sequence of `Run` objects or a mapping of name to
    either a `Run` or a plain iterable of ids in rank order.

    ``depth`` truncates each list before fusing and bounds peak memory at
    roughly ``len(runs) * depth`` entries regardless of how long the inputs
    are. ``top_k`` selects with a heap instead of sorting the whole map, which
    is what you want when the fused set is large and you are returning ten rows.

    ``normalize`` divides by the highest score the configuration can produce,
    putting the result in (0, 1] so that ``min_score`` keeps its meaning when
    you change ``k``, change the weights, or lose a retriever.
    """
    if int(k) != k or k < 0:
        raise FusionError(f"k must be a non-negative integer, got {k!r}")
    if top_k is not None and top_k < 1:
        raise FusionError(f"top_k must be at least 1, got {top_k}")

    prepared = _prepare(runs, depth=depth, tie=tie)
    resolved = _resolve_weights(prepared, weights, on_missing)

    scores: dict = {}
    for name, run in prepared.items():
        weight = resolved[name]
        if weight == 0.0:
            continue
        for doc_id, rank in run.ranks.items():
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)

    if normalize:
        ceiling = _ceiling(resolved, k)
        scores = {doc_id: value / ceiling for doc_id, value in scores.items()}

    if min_score > 0.0:
        scores = {d: v for d, v in scores.items() if v >= min_score}

    return FusedRun(
        scores=scores,
        ranked=_order(scores, top_k),
        method="rrf",
        weights=resolved,
        k=k,
        normalized=normalize,
        runs=prepared,
    )


def _rescale(values: Sequence[float], method: str) -> list:
    if method == RAW:
        return list(values)
    if method == MINMAX:
        low, high = min(values), max(values)
        spread = high - low
        if spread == 0.0:
            # Every candidate carries the same score. There is no information
            # here to spread over [0, 1], and pretending otherwise is how
            # min-max fusion turns float noise into a ranking.
            return [0.0] * len(values)
        return [(v - low) / spread for v in values]
    if method == ZSCORE:
        if len(values) < 2:
            return [0.0] * len(values)
        mean = statistics.fmean(values)
        deviation = statistics.pstdev(values)
        if deviation == 0.0:
            return [0.0] * len(values)
        return [(v - mean) / deviation for v in values]
    raise FusionError(f"unknown method {method!r}, expected one of {LINEAR_METHODS}")


def linear_fuse(
    scored_runs: Mapping[str, Sequence[tuple[str, float]]],
    *,
    weights: Mapping[str, float] | None = None,
    method: str = MINMAX,
    top_k: int | None = None,
    min_score: float = 0.0,
) -> FusedRun:
    """Rescale each retriever's scores and add them up.

    The obvious alternative to RRF, kept here because it is the thing I tried
    first and because a claim that RRF wins should come with the loser in the
    same repository. It reads each retriever's raw scores, so it can express
    "this match is much better than that one", which rank-based fusion throws
    away.

    What it cannot survive is a retriever whose scores are compressed. A large
    contrastive image encoder returns a top-200 spread across a couple of
    hundredths of cosine; min-max stretches that couple of hundredths across
    the full [0, 1] and the noise arrives with the same weight as signal from a
    retriever whose scores actually separate. ``bench/bench_linear.py`` measures
    it. Absent documents are another trap: they score 0 after rescaling, which
    is the value of the worst candidate seen rather than "unknown".
    """
    if not scored_runs:
        raise FusionError("no runs to fuse")
    if weights is None:
        weights = dict.fromkeys(scored_runs, 1.0)
    missing = [n for n in scored_runs if n not in weights]
    if missing:
        raise FusionError("no weight given for " + ", ".join(sorted(missing)))

    scores: dict = {}
    runs: dict = {}
    resolved: dict = {}
    for name, pairs in scored_runs.items():
        pairs = list(pairs)
        if not pairs:
            raise FusionError(f"run {name!r} is empty")
        weight = float(weights[name])
        if weight < 0:
            raise FusionError(f"negative weight for {name!r}")
        resolved[name] = weight
        rescaled = _rescale([score for _, score in pairs], method)
        for (doc_id, _), value in zip(pairs, rescaled, strict=True):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight * value
        runs[name] = Run.from_scores(name, pairs)

    if min_score > 0.0:
        scores = {d: v for d, v in scores.items() if v >= min_score}

    return FusedRun(
        scores=scores,
        ranked=_order(scores, top_k),
        method=f"linear-{method}",
        weights=resolved,
        k=None,
        normalized=False,
        runs=runs,
    )
