"""Fusion arithmetic, and the three configurations that used to break it."""

from __future__ import annotations

import pytest

from rankfusion import FusedRun, FusionError, Run, fuse, linear_fuse

THREE = {"a": ["x", "y", "z"], "b": ["y", "z", "x"]}


def test_rrf_scores_match_the_formula_by_hand():
    fused = fuse(THREE, k=60, normalize=False)
    assert fused.scores["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused.scores["x"] == pytest.approx(1 / 61 + 1 / 63)
    assert fused.ranked == ["y", "x", "z"]


def test_normalising_puts_a_document_ranked_first_everywhere_at_exactly_one():
    fused = fuse({"a": ["x", "y"], "b": ["x", "z"]}, k=60)
    assert fused.scores["x"] == pytest.approx(1.0)
    assert max(fused.scores.values()) <= 1.0


def test_k_zero_is_legal_and_makes_rank_one_worth_everything():
    fused = fuse({"a": ["x", "y"]}, k=0, normalize=False)
    assert fused.scores["x"] == pytest.approx(1.0)
    assert fused.scores["y"] == pytest.approx(0.5)


def test_losing_a_retriever_shrinks_raw_scores_by_exactly_its_weight_share():
    """The failure that empties a result page: the tuned cut-off does not move."""
    weights = {"visual": 0.8, "lexical": 0.2}
    both = fuse(
        {"visual": ["x"], "lexical": ["x"]}, weights=weights, normalize=False
    )
    alone = fuse(
        {"visual": ["x"]}, weights=weights, on_missing="skip", normalize=False
    )
    assert alone.scores["x"] == pytest.approx(0.8 * both.scores["x"])


def test_normalised_scores_are_identical_whether_you_drop_or_renormalise():
    """So the missing-retriever policy stops being a decision anyone can get wrong."""
    dropped = fuse(
        {"visual": ["x", "y", "z"]},
        weights={"visual": 0.8, "lexical": 0.2},
        on_missing="skip",
    )
    renormalised = fuse({"visual": ["x", "y", "z"]}, weights={"visual": 1.0})
    assert dropped.scores == pytest.approx(renormalised.scores)


def test_a_missing_run_raises_by_default_because_silent_degradation_is_worse():
    with pytest.raises(FusionError, match="not here"):
        fuse({"visual": ["x"]}, weights={"visual": 0.8, "lexical": 0.2})


def test_every_run_present_must_be_weighted_explicitly():
    with pytest.raises(FusionError, match="no weight given"):
        fuse(THREE, weights={"a": 1.0})


def test_min_score_filters_after_normalisation():
    # Normalised, rank r scores 11/(10+r), so 0.9 keeps exactly the first two.
    fused = fuse({"a": [f"d{i}" for i in range(50)]}, k=10, min_score=0.9)
    assert fused.ranked == ["d0", "d1"]
    assert all(score >= 0.9 for score in fused.scores.values())


def test_top_k_returns_exactly_the_prefix_a_full_sort_would_have():
    everything = fuse(THREE)
    assert fuse(THREE, top_k=2).ranked == everything.ranked[:2]


def test_documents_with_equal_fused_scores_are_ordered_by_id_not_by_luck():
    forward = fuse({"a": ["x", "y"], "b": ["y", "x"]})
    backward = fuse({"b": ["y", "x"], "a": ["x", "y"]})
    assert forward.scores["x"] == pytest.approx(forward.scores["y"])
    assert forward.ranked == backward.ranked == ["x", "y"]


def test_depth_reads_only_that_far_into_a_lazy_run():
    reads = []

    def stream():
        for index in range(10_000):
            reads.append(index)
            yield f"d{index}"

    fused = fuse({"a": stream()}, depth=7)
    assert len(fused.scores) == 7
    assert len(reads) == 7


def test_a_sequence_of_run_objects_works_as_well_as_a_mapping():
    runs = [Run.from_ranking("a", ["x", "y"]), Run.from_ranking("b", ["y", "x"])]
    assert fuse(runs).scores == fuse({"a": ["x", "y"], "b": ["y", "x"]}).scores


def test_contributions_separate_never_returned_it_from_not_in_this_fusion():
    fused = fuse({"visual": ["x", "y"], "lexical": ["y"]}, k=60)
    parts = fused.contributions("x")
    assert parts["lexical"] == 0.0
    assert parts["visual"] > 0.0
    assert sum(parts.values()) == pytest.approx(fused.scores["x"])


def test_explain_names_the_rank_each_retriever_gave():
    fused = fuse({"visual": ["x", "y"], "lexical": ["y"]})
    assert "visual=1" in fused.explain("x")
    assert "lexical=-" in fused.explain("x")
    assert "not in the fused result" in fused.explain("nope")


def test_explain_answers_for_a_document_top_k_cut_off():
    """The document somebody is asking about is usually the one that dropped out."""
    fused = fuse({"visual": ["x", "y", "z"]}, top_k=1)
    assert fused.ranked == ["x"]
    assert "below the top_k cut" in fused.explain("z")
    assert fused.contributions("z")["visual"] > 0.0


def test_trec_lines_number_rows_from_one():
    fused = fuse({"a": ["x", "y"]})
    lines = list(fused.to_trec_lines("q1", tag="mine"))
    assert lines[0].startswith("q1 Q0 x 1 ")
    assert lines[0].endswith(" mine")
    assert len(lines) == len(fused) == 2


@pytest.mark.parametrize(
    ("runs", "kwargs"),
    [
        ({}, {}),
        ({"a": []}, {}),
        ({"a": ["x"]}, {"k": -1}),
        ({"a": ["x"]}, {"k": 1.5}),
        ({"a": ["x"]}, {"top_k": 0}),
        ({"a": ["x"]}, {"weights": {"a": -1.0}}),
        ({"a": ["x"]}, {"weights": {"a": 0.0}}),
        ({"a": ["x"]}, {"tie": "dense"}),
        ({"a": ["x"]}, {"on_missing": "shrug"}),
    ],
)
def test_configurations_that_cannot_mean_anything_are_refused(runs, kwargs):
    with pytest.raises(FusionError):
        fuse(runs, **kwargs)


def test_a_bare_list_inside_a_sequence_of_runs_is_a_clear_error():
    with pytest.raises(FusionError, match="Run objects"):
        fuse([["x", "y"]])


def test_duplicate_run_names_are_refused():
    with pytest.raises(FusionError, match="duplicate"):
        fuse([Run.from_ranking("a", ["x"]), Run.from_ranking("a", ["y"])])


# ---------------------------------------------------------------- linear_fuse


def test_minmax_on_a_run_where_every_score_is_identical_stays_flat():
    """No information to spread over [0, 1]; inventing an order here is the bug."""
    fused = linear_fuse({"a": [("x", 0.5), ("y", 0.5), ("z", 0.5)]}, method="minmax")
    assert set(fused.scores.values()) == {0.0}


def test_zscore_on_a_single_document_does_not_divide_by_zero():
    assert linear_fuse({"a": [("x", 0.5)]}, method="zscore").scores["x"] == 0.0


def test_one_outlier_rewrites_a_minmax_ranking_and_leaves_rrf_untouched():
    """Measured across a collection in bench/bench_linear.py; this is the mechanism."""
    scored = {
        "visual": [("x", 0.31), ("y", 0.30), ("z", 0.29)],
        "lexical": [("z", 0.9), ("y", 0.6), ("x", 0.1)],
    }
    spiked = dict(scored, visual=[("x", 3.0), ("y", 0.30), ("z", 0.29)])
    weights = {"visual": 0.8, "lexical": 0.2}

    assert linear_fuse(scored, weights=weights).ranked != linear_fuse(
        spiked, weights=weights
    ).ranked

    as_runs = {name: Run.from_scores(name, pairs) for name, pairs in scored.items()}
    as_runs_spiked = {name: Run.from_scores(name, pairs) for name, pairs in spiked.items()}
    assert fuse(as_runs, weights=weights).ranked == fuse(as_runs_spiked, weights=weights).ranked


def test_raw_linear_fusion_lets_the_wider_score_range_win():
    scored = {"visual": [("x", 0.31), ("y", 0.30)], "lexical": [("y", 9.0), ("x", 1.0)]}
    assert linear_fuse(scored, method="raw").ranked[0] == "y"


def test_linear_fuse_reports_its_method_and_keeps_min_score():
    fused = linear_fuse({"a": [("x", 1.0), ("y", 0.0)]}, method="minmax", min_score=0.5)
    assert isinstance(fused, FusedRun)
    assert fused.method == "linear-minmax"
    assert fused.ranked == ["x"]


@pytest.mark.parametrize(
    ("scored", "kwargs"),
    [
        ({}, {}),
        ({"a": []}, {}),
        ({"a": [("x", 1.0)]}, {"method": "softmax"}),
        ({"a": [("x", 1.0)]}, {"weights": {"b": 1.0}}),
        ({"a": [("x", 1.0)]}, {"weights": {"a": -1.0}}),
    ],
)
def test_linear_fuse_refuses_what_it_cannot_compute(scored, kwargs):
    with pytest.raises(FusionError):
        linear_fuse(scored, **kwargs)
