"""A generative model of two retrievers disagreeing, so the sweeps are runnable.

Every number in the README came out of this file. It is a simulator, not a test
collection, and the README says so; the honest reason it exists is that a
benchmark a reader cannot rerun is worth nothing, and the run files from a real
hybrid index are neither mine to publish nor small enough to clone. Point the
CLI at your own TREC runs to get the same sweeps on real data.

The model has four parameters that matter and two that only look like they do.

What matters:

``separation``
    how far a relevant document's score sits above the noise, in units of the
    retriever's own noise. This is retrieval quality.
``blind``
    the probability that a retriever simply does not return a relevant document
    at any depth. A photo of a heron on a jetty at dawn is trivial for an image
    encoder and invisible to a text index whose only handle on it is the
    caption "IMG_4471". Asymmetric blind spots are the entire argument for
    hybrid retrieval, and they are what fusion has to exploit.
``score_rho`` and ``blind_rho``
    how correlated the two retrievers' noise and blind spots are. At rho 1.0
    the second retriever adds nothing and fusion cannot help; at 0.0 they are
    independent, which flatters fusion more than reality does.

What only looks like it matters, for RRF: ``base`` and ``spread``, the centre
and width of the raw score distribution. RRF sees ranks, so it is invariant to
any monotone rescaling of scores and these two change nothing at all. They are
here because `linear_fuse` is not invariant, and because ``spread`` interacts
with ``quantize``: a contrastive image encoder's top 200 cosines land inside a
couple of hundredths, so serialising them through an API that rounds to three
decimals leaves about 25 distinct values shared between 200 documents, with
tied groups averaging 28 documents wide. That is where `bench_ties.py` starts.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist

NORMAL = NormalDist()


@dataclass(frozen=True)
class Retriever:
    """One simulated retriever."""

    name: str
    separation: float
    blind: float
    base: float = 0.5
    spread: float = 0.1


@dataclass(frozen=True)
class Scenario:
    """A whole simulated collection."""

    retrievers: Sequence[Retriever]
    pool: int = 2000
    relevant: int = 25
    fetch: int = 1000
    score_rho: float = 0.35
    blind_rho: float = 0.20
    quantize: int = 4
    seed: int = 20240817


@dataclass
class Query:
    """One query: the truth, and what each retriever returned."""

    query_id: str
    relevant: set
    scored: dict = field(default_factory=dict)

    def rankings(self) -> dict:
        return {name: [doc for doc, _ in pairs] for name, pairs in self.scored.items()}


#: Two retrievers shaped like the image and text sides of a stock photo search.
#: The image side is stronger and its scores are compressed into a narrow band
#: of cosine; the text side is weaker, misses more, and separates cleanly.
HYBRID = Scenario(
    retrievers=(
        Retriever("visual", separation=2.2, blind=0.22, base=0.28, spread=0.012),
        Retriever("lexical", separation=1.7, blind=0.40, base=0.55, spread=0.180),
    )
)


def _correlated(shared: float, own: float, rho: float) -> float:
    return rho * shared + (1.0 - rho * rho) ** 0.5 * own


def generate(scenario: Scenario = HYBRID, n_queries: int = 300) -> Iterator[Query]:
    """Yield ``n_queries`` simulated queries. Deterministic given the seed."""
    rng = random.Random(scenario.seed)
    thresholds = {r.name: NORMAL.inv_cdf(r.blind) for r in scenario.retrievers}

    for index in range(n_queries):
        docs = [f"d{index}-{i}" for i in range(scenario.pool)]
        relevant = set(rng.sample(docs, scenario.relevant))
        raw = {r.name: [] for r in scenario.retrievers}

        for doc in docs:
            shared_score = rng.gauss(0.0, 1.0)
            shared_blind = rng.gauss(0.0, 1.0)
            is_relevant = doc in relevant
            for retriever in scenario.retrievers:
                noise = _correlated(shared_score, rng.gauss(0.0, 1.0), scenario.score_rho)
                signal = 0.0
                if is_relevant:
                    visibility = _correlated(
                        shared_blind, rng.gauss(0.0, 1.0), scenario.blind_rho
                    )
                    # Below the threshold the retriever is blind to this
                    # document: no signal at all, not merely a weaker one.
                    if visibility > thresholds[retriever.name]:
                        signal = retriever.separation
                value = retriever.base + retriever.spread * (noise + signal)
                raw[retriever.name].append((doc, value))

        scored = {}
        for name, pairs in raw.items():
            pairs.sort(key=lambda pair: -pair[1])
            top = pairs[: scenario.fetch]
            if scenario.quantize is not None:
                top = [(doc, round(value, scenario.quantize)) for doc, value in top]
            scored[name] = top
        yield Query(query_id=f"q{index}", relevant=relevant, scored=scored)


def shuffle_ties(pairs: Sequence, rng: random.Random) -> list:
    """Reorder documents that share a score, leaving the score order intact.

    This is what a sharded index does to you for free. Two identical queries,
    two different orders inside every tied group, because the segments answered
    in a different order. Nothing above the tie changes, so it looks harmless.
    """
    out: list = []
    group: list = []
    previous = None
    for doc, score in pairs:
        if previous is not None and score != previous:
            rng.shuffle(group)
            out.extend(group)
            group = []
        group.append((doc, score))
        previous = score
    rng.shuffle(group)
    out.extend(group)
    return out


def tie_stats(pairs: Sequence) -> tuple:
    """``(n, distinct_scores, largest_tied_group)`` for one returned list."""
    counts: dict = {}
    for _, score in pairs:
        counts[score] = counts.get(score, 0) + 1
    return len(pairs), len(counts), max(counts.values()) if counts else 0
