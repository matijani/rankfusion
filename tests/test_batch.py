"""Resuming a batch, including from the file a killed process left behind."""

from __future__ import annotations

import json

import pytest

from rankfusion import BatchFuser, FusionError, fuse

ITEMS = [(f"q{i}", {"a": [f"d{i}", "shared"]}) for i in range(6)]


def _handle(_query_id, runs):
    return {"top": fuse(runs, top_k=2).ranked}


def _ids(path):
    return [json.loads(line)["query_id"] for line in path.read_text().splitlines()]


def test_a_completed_batch_writes_one_record_per_query(tmp_path):
    out = tmp_path / "fused.jsonl"
    with BatchFuser(out) as batch:
        stats = batch.run(ITEMS, _handle)
    assert stats.processed == 6
    assert _ids(out) == [f"q{i}" for i in range(6)]
    assert "processed=6" in str(stats)


def test_a_second_run_skips_what_the_first_one_finished(tmp_path):
    out = tmp_path / "fused.jsonl"
    with BatchFuser(out) as batch:
        batch.run(ITEMS[:3], _handle)
    with BatchFuser(out) as batch:
        stats = batch.run(ITEMS, _handle)
    assert (stats.skipped, stats.processed) == (3, 3)
    assert _ids(out) == [f"q{i}" for i in range(6)]


def test_a_torn_last_line_is_truncated_and_that_query_is_redone(tmp_path):
    """What a process killed mid-write actually leaves on disk."""
    out = tmp_path / "fused.jsonl"
    with BatchFuser(out) as batch:
        batch.run(ITEMS[:3], _handle)
    with open(out, "a", encoding="utf-8") as handle:
        handle.write('{"query_id": "q3", "top": ["d3", "sha')

    with BatchFuser(out) as batch:
        stats = batch.run(ITEMS, _handle)
    assert stats.recovered_bytes > 0
    assert stats.skipped == 3
    assert _ids(out) == [f"q{i}" for i in range(6)]


def test_a_complete_but_unparseable_line_also_truncates(tmp_path):
    out = tmp_path / "fused.jsonl"
    with BatchFuser(out) as batch:
        batch.run(ITEMS[:3], _handle)
    with open(out, "a", encoding="utf-8") as handle:
        handle.write("{not json at all}\n")

    completed, dropped = BatchFuser.recover(out)
    assert completed == {"q0", "q1", "q2"}
    assert dropped == len("{not json at all}\n")
    assert json.loads(out.read_text().splitlines()[-1])["query_id"] == "q2"


def test_a_record_without_a_query_id_does_not_count_as_progress(tmp_path):
    out = tmp_path / "fused.jsonl"
    out.write_text('{"top": ["x"]}\n')
    completed, dropped = BatchFuser.recover(out)
    assert completed == set()
    assert dropped == len('{"top": ["x"]}\n')


def test_resume_false_starts_the_file_over(tmp_path):
    out = tmp_path / "fused.jsonl"
    with BatchFuser(out) as batch:
        batch.run(ITEMS[:3], _handle)
    with BatchFuser(out, resume=False) as batch:
        stats = batch.run(ITEMS, _handle)
    assert stats.skipped == 0
    assert _ids(out) == [f"q{i}" for i in range(6)]


def test_a_failing_query_is_recorded_and_retried_next_time(tmp_path):
    out = tmp_path / "fused.jsonl"
    calls = []

    def flaky(query_id, runs):
        calls.append(query_id)
        if query_id == "q2" and calls.count("q2") == 1:
            raise RuntimeError("retriever timed out")
        return _handle(query_id, runs)

    with BatchFuser(out) as batch:
        stats = batch.run(ITEMS, flaky)
    assert stats.failed == 1
    assert stats.processed == 5
    assert "q2: RuntimeError: retriever timed out" in stats.errors

    with BatchFuser(out) as batch:
        stats = batch.run(ITEMS, flaky)
    assert stats.processed == 1
    assert set(_ids(out)) == {f"q{i}" for i in range(6)}


def test_on_error_raise_lets_the_exception_out(tmp_path):
    def broken(_query_id, _runs):
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError), BatchFuser(tmp_path / "x.jsonl", on_error="raise") as batch:
        batch.run(ITEMS, broken)


def test_limit_stops_early_and_the_rest_is_picked_up_later(tmp_path):
    out = tmp_path / "fused.jsonl"
    with BatchFuser(out, flush_every=1) as batch:
        batch.run(ITEMS, _handle, limit=2)
    assert _ids(out) == ["q0", "q1"]
    with BatchFuser(out) as batch:
        assert batch.run(ITEMS, _handle).processed == 4


def test_the_output_directory_is_created_if_it_is_missing(tmp_path):
    out = tmp_path / "deep" / "deeper" / "fused.jsonl"
    with BatchFuser(out) as batch:
        batch.run(ITEMS[:1], _handle)
    assert out.exists()


def test_using_a_closed_fuser_is_an_error_not_a_silent_no_op(tmp_path):
    batch = BatchFuser(tmp_path / "x.jsonl")
    with pytest.raises(FusionError, match="not open"):
        batch.write("q1", {})
    with pytest.raises(FusionError, match="not open"):
        batch.run(ITEMS, _handle)


@pytest.mark.parametrize("kwargs", [{"on_error": "shrug"}, {"flush_every": 0}])
def test_nonsense_configuration_is_refused_at_construction(tmp_path, kwargs):
    with pytest.raises(FusionError):
        BatchFuser(tmp_path / "x.jsonl", **kwargs)


def test_opening_twice_is_harmless_and_closing_twice_is_too(tmp_path):
    batch = BatchFuser(tmp_path / "x.jsonl")
    batch.open().open()
    batch.write("q1", {"top": []})
    batch.close()
    batch.close()
    assert _ids(tmp_path / "x.jsonl") == ["q1"]
