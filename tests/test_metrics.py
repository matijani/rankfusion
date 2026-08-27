"""Metrics, including the conventions that quietly change what a number means."""

from __future__ import annotations

import math

import pytest

from rankfusion import ndcg_at_k, recall_at_k, reciprocal_rank, top_k_overlap

RANKED = ["a", "b", "c", "d", "e"]


def test_recall_counts_hits_against_the_size_of_the_relevant_set():
    assert recall_at_k(RANKED, {"a", "c", "zz"}, 3) == pytest.approx(2 / 3)


def test_recall_of_a_query_with_no_judgements_is_zero_not_one():
    """Otherwise unjudged queries silently inflate every mean in a sweep."""
    assert recall_at_k(RANKED, set(), 10) == 0.0


def test_reciprocal_rank_finds_the_first_hit_and_gives_up_cleanly():
    assert reciprocal_rank(RANKED, {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"nope"}) == 0.0


def test_ndcg_is_one_when_the_ranking_is_the_ideal_one():
    qrels = {"a": 3, "b": 2, "c": 1}
    assert ndcg_at_k(RANKED, qrels, 3) == pytest.approx(1.0)


def test_ndcg_discounts_by_position():
    perfect = ndcg_at_k(["a", "b"], {"a": 1, "b": 1}, 2)
    swapped = ndcg_at_k(["z", "a"], {"a": 1, "b": 1}, 2)
    assert perfect == pytest.approx(1.0)
    assert swapped == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))


def test_ndcg_without_judgements_is_zero_rather_than_a_division_by_zero():
    assert ndcg_at_k(RANKED, {}, 5) == 0.0
    assert ndcg_at_k(RANKED, {"a": 0}, 5) == 0.0


def test_top_k_overlap_is_a_set_measure_and_ignores_order():
    assert top_k_overlap(["a", "b"], ["b", "a"], 2) == 1.0
    assert top_k_overlap(["a", "b"], ["a", "z"], 2) == pytest.approx(1 / 3)
    assert top_k_overlap([], [], 5) == 1.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: recall_at_k(RANKED, {"a"}, 0),
        lambda: ndcg_at_k(RANKED, {"a": 1}, 0),
        lambda: top_k_overlap(RANKED, RANKED, 0),
    ],
)
def test_a_cut_off_below_one_is_an_error(call):
    with pytest.raises(ValueError):
        call()
