"""TREC file handling, including the files that are not quite TREC files."""

from __future__ import annotations

import io

import pytest

from rankfusion import (
    ORDINAL,
    TrecFormatError,
    fuse,
    iter_trec_run,
    read_qrels,
    read_trec_run,
    write_trec_run,
)

RUN = """\
# a comment, and a blank line below

q1 Q0 docA 1 0.900 sys
q1 Q0 docB 2 0.800 sys
q1 Q0 docC 3 0.800 sys
q2 Q0 docD 1 0.700 sys
"""

QRELS = """\
q1 0 docA 2
q1 0 docB 0
q2 0 docD 1
"""


def test_reading_a_run_groups_by_query_and_uses_the_score_column():
    runs = read_trec_run(io.StringIO(RUN), name="sys")
    assert set(runs) == {"q1", "q2"}
    # docB and docC tie on 0.800, so competition ranking gives them both rank 2.
    assert runs["q1"].ranks == {"docA": 1, "docB": 2, "docC": 2}


def test_the_tie_policy_of_the_file_can_be_overridden_on_read():
    runs = read_trec_run(io.StringIO(RUN), tie=ORDINAL, name="sys")
    assert runs["q1"].ranks == {"docA": 1, "docB": 2, "docC": 3}


def test_depth_applies_per_query_while_reading():
    runs = read_trec_run(io.StringIO(RUN), depth=1, name="sys")
    assert len(runs["q1"]) == 1


def test_iterating_yields_one_query_at_a_time_without_reading_ahead():
    """A run file for a million queries has to be usable one query at a time."""
    stream = iter_trec_run(io.StringIO(RUN), name="sys")
    first_id, first_run = next(stream)
    assert first_id == "q1"
    assert len(first_run) == 3
    assert [qid for qid, _ in stream] == ["q2"]


def test_a_query_that_reappears_after_its_block_is_refused():
    scrambled = "q1 Q0 a 1 0.9 s\nq2 Q0 b 1 0.9 s\nq1 Q0 c 1 0.8 s\n"
    with pytest.raises(TrecFormatError, match="reappears"):
        list(iter_trec_run(io.StringIO(scrambled), name="s"))


def test_a_short_line_names_its_line_number():
    with pytest.raises(TrecFormatError, match="line 2"):
        list(iter_trec_run(io.StringIO("q1 Q0 a 1 0.9 s\nq1 Q0 b\n"), name="s"))


def test_a_score_column_that_is_not_a_number_names_its_line_number():
    with pytest.raises(TrecFormatError, match="line 1"):
        list(iter_trec_run(io.StringIO("q1 Q0 a 1 high s\n"), name="s"))


def test_qrels_keep_explicit_zero_judgements():
    qrels = read_qrels(io.StringIO(QRELS))
    assert qrels == {"q1": {"docA": 2, "docB": 0}, "q2": {"docD": 1}}


def test_a_malformed_qrels_line_is_refused():
    with pytest.raises(TrecFormatError, match="line 1"):
        read_qrels(io.StringIO("q1 0 docA\n"))
    with pytest.raises(TrecFormatError, match="not an integer"):
        read_qrels(io.StringIO("q1 0 docA yes\n"))


def test_run_files_survive_a_round_trip_through_disk(tmp_path):
    source = tmp_path / "sys.run"
    source.write_text(RUN)
    runs = read_trec_run(source)
    assert next(iter(runs.values())).name == "sys"

    fused = fuse({"sys": runs["q1"]})
    out = tmp_path / "fused.run"
    written = write_trec_run(out, fused.to_trec_lines("q1"))
    assert written == 3

    again = read_trec_run(out)
    assert again["q1"].ranks["docA"] == 1


def test_write_trec_run_accepts_an_open_handle_and_leaves_it_open():
    buffer = io.StringIO()
    assert write_trec_run(buffer, ["q1 Q0 a 1 1.0 s"]) == 1
    assert buffer.getvalue() == "q1 Q0 a 1 1.0 s\n"
    buffer.write("still open")
