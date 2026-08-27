"""Ranking behaviour, mostly around ties."""

from __future__ import annotations

import random

import pytest

from rankfusion import ORDINAL, FusionError, Run, ranks_from_scores

TIED = [("a", 0.9), ("b", 0.8), ("c", 0.8), ("d", 0.8), ("e", 0.5)]


def test_competition_ranking_shares_the_best_rank_in_a_tied_group():
    ranks = ranks_from_scores(TIED)
    assert ranks == {"a": 1, "b": 2, "c": 2, "d": 2, "e": 5}


def test_ordinal_ranking_hands_out_distinct_ranks_inside_a_tie():
    ranks = ranks_from_scores(TIED, tie=ORDINAL)
    assert sorted(ranks.values()) == [1, 2, 3, 4, 5]


def test_competition_ranks_do_not_depend_on_the_order_of_the_input():
    """The whole point: shuffling a tied group must not move anything."""
    rng = random.Random(4)
    baseline = ranks_from_scores(TIED)
    for _ in range(25):
        shuffled = TIED[:]
        rng.shuffle(shuffled)
        assert ranks_from_scores(shuffled) == baseline


def test_ordinal_ranks_do_depend_on_the_order_of_the_input():
    reordered = [TIED[0], TIED[3], TIED[2], TIED[1], TIED[4]]
    assert ranks_from_scores(reordered, tie=ORDINAL) != ranks_from_scores(TIED, tie=ORDINAL)


def test_duplicate_ids_keep_their_best_rank():
    ranks = ranks_from_scores([("a", 0.9), ("b", 0.7), ("a", 0.1)])
    assert ranks == {"a": 1, "b": 2}


def test_depth_stops_after_that_many_distinct_ids():
    ranks = ranks_from_scores(TIED, depth=2)
    assert set(ranks) == {"a", "b"}


def test_from_ranking_reads_only_as_far_as_depth():
    """A run file with ten million lines must not be read to the end."""
    consumed = []

    def stream():
        for index in range(1_000_000):
            consumed.append(index)
            yield f"d{index}"

    run = Run.from_ranking("visual", stream(), depth=5)
    assert len(run) == 5
    assert len(consumed) == 5


def test_truncate_drops_ranks_past_the_cut_including_whole_tied_groups():
    run = Run.from_scores("visual", TIED)
    assert set(run.truncate(2).ranks) == {"a", "b", "c", "d"}
    assert set(run.truncate(1).ranks) == {"a"}


def test_doc_ids_breaks_ties_by_id_so_the_order_is_reproducible():
    run = Run.from_scores("visual", TIED)
    assert run.doc_ids() == ["a", "b", "c", "d", "e"]


def test_rank_and_contains_report_what_the_retriever_saw():
    run = Run.from_scores("visual", TIED)
    assert run.rank("c") == 2
    assert run.rank("zzz") is None
    assert "e" in run
    assert "zzz" not in run


@pytest.mark.parametrize(
    "kwargs",
    [{"tie": "dense"}, {"depth": 0}, {"depth": -3}],
)
def test_bad_arguments_are_refused_rather_than_guessed(kwargs):
    with pytest.raises(FusionError):
        ranks_from_scores(TIED, **kwargs)


def test_run_refuses_a_depth_below_one():
    with pytest.raises(FusionError):
        Run.from_ranking("visual", ["a"], depth=0)
    with pytest.raises(FusionError):
        Run.from_scores("visual", TIED).truncate(0)


def test_truncating_an_empty_run_is_a_no_op():
    empty = Run("visual", {})
    assert empty.truncate(10) is empty
    assert len(empty) == 0
