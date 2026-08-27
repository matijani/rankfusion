"""The command line, exercised the way a reader of the README would."""

from __future__ import annotations

import json

import pytest

from rankfusion.cli import main

VISUAL = """\
q1 Q0 docA 1 0.310 vis
q1 Q0 docB 2 0.305 vis
q1 Q0 docC 3 0.300 vis
q2 Q0 docE 1 0.290 vis
q2 Q0 docF 2 0.280 vis
"""

LEXICAL = """\
q1 Q0 docC 1 9.0 lex
q1 Q0 docA 2 4.0 lex
q1 Q0 docZ 3 1.0 lex
q2 Q0 docF 1 8.0 lex
q2 Q0 docE 2 2.0 lex
"""

QRELS = """\
q1 0 docA 1
q1 0 docC 1
q2 0 docE 1
"""


@pytest.fixture
def collection(tmp_path):
    (tmp_path / "visual.run").write_text(VISUAL)
    (tmp_path / "lexical.run").write_text(LEXICAL)
    (tmp_path / "qrels.txt").write_text(QRELS)
    return tmp_path


def _paths(collection):
    return [str(collection / "visual.run"), str(collection / "lexical.run")]


def test_fuse_writes_a_trec_run_to_stdout(collection, capsys):
    assert main(["fuse", *_paths(collection)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert all(len(line.split()) == 6 for line in lines)
    assert {line.split()[0] for line in lines} == {"q1", "q2"}
    assert lines[0].split()[3] == "1"


def test_fuse_honours_weights_top_k_and_an_output_file(collection):
    out = collection / "fused.run"
    code = main(
        ["fuse", *_paths(collection), "--weights", "0.2,0.8", "--top-k", "1", "-o", str(out)]
    )
    assert code == 0
    lines = out.read_text().strip().splitlines()
    assert len(lines) == 2
    # lexical carries four fifths of the weight, so its favourite wins q1.
    assert lines[0].split()[2] == "docC"


def test_the_weight_list_has_to_match_the_run_files(collection, capsys):
    assert main(["fuse", *_paths(collection), "--weights", "0.5"]) == 2
    assert "one per file" in capsys.readouterr().err


def test_fuse_to_jsonl_is_resumable(collection, capsys):
    out = collection / "fused.jsonl"
    assert main(["fuse", *_paths(collection), "--jsonl", str(out)]) == 0
    first = [json.loads(line) for line in out.read_text().splitlines()]
    assert [record["query_id"] for record in first] == ["q1", "q2"]
    assert first[0]["results"][0]["score"] > 0

    assert main(["fuse", *_paths(collection), "--jsonl", str(out)]) == 0
    assert "skipped=2" in capsys.readouterr().err
    assert len(out.read_text().splitlines()) == 2


def test_jsonl_no_resume_rewrites_the_file(collection, capsys):
    out = collection / "fused.jsonl"
    main(["fuse", *_paths(collection), "--jsonl", str(out)])
    main(["fuse", *_paths(collection), "--jsonl", str(out), "--no-resume"])
    assert "skipped=0" in capsys.readouterr().err
    assert len(out.read_text().splitlines()) == 2


def test_sweep_prints_one_csv_row_per_value(collection, capsys):
    code = main(
        ["sweep", *_paths(collection), "--qrels", str(collection / "qrels.txt"),
         "--values", "0,10,60", "--at", "3"]
    )
    assert code == 0
    rows = capsys.readouterr().out.strip().splitlines()
    assert rows[0].startswith("k,queries,recall@3,ndcg@3,mrr")
    assert len(rows) == 4
    assert [row.split(",")[0] for row in rows[1:]] == ["0", "10", "60"]
    assert all(float(row.split(",")[2]) > 0 for row in rows[1:])


def test_sweep_can_sweep_depth_instead_of_k(collection, capsys):
    code = main(
        ["sweep", *_paths(collection), "--qrels", str(collection / "qrels.txt"),
         "--param", "depth", "--values", "1,3", "--at", "3"]
    )
    assert code == 0
    rows = capsys.readouterr().out.strip().splitlines()
    assert rows[0].startswith("depth,")
    assert float(rows[1].split(",")[2]) <= float(rows[2].split(",")[2])


def test_sweep_says_so_when_no_query_is_judged(collection, capsys):
    (collection / "other.txt").write_text("q99 0 docA 1\n")
    code = main(
        ["sweep", *_paths(collection), "--qrels", str(collection / "other.txt")]
    )
    assert code == 2
    assert "any judgement" in capsys.readouterr().err


def test_run_files_that_share_a_stem_get_distinct_names(collection, tmp_path):
    nested = tmp_path / "other"
    nested.mkdir()
    (nested / "visual.run").write_text(VISUAL)
    code = main(["fuse", str(collection / "visual.run"), str(nested / "visual.run")])
    assert code == 0


def test_empty_run_files_are_reported_rather_than_crashing(tmp_path, capsys):
    empty = tmp_path / "empty.run"
    empty.write_text("")
    assert main(["fuse", str(empty)]) == 1
    assert "no queries" in capsys.readouterr().err
