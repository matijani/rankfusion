"""Reading and writing TREC run and qrels files, without loading them.

A run file for a million queries is tens of gigabytes. `iter_trec_run` streams
it, yielding one query at a time, so a sweep over the whole file costs the
memory of the largest single query rather than the file. That only works if the
file is grouped by query id, which every tool that writes these produces and no
format document promises, so a query id that reappears after its block closed
raises instead of quietly producing two half results.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import IO

from .ranking import COMPETITION, FusionError, Run

PathLike = str | os.PathLike


class TrecFormatError(FusionError):
    """A run or qrels file that does not parse, with the line number."""


def _open(source: PathLike | IO[str]) -> tuple[IO[str], bool]:
    if hasattr(source, "read"):
        return source, False  # type: ignore[return-value]
    # The caller owns the handle and closes it; a context manager here would
    # shut the file before the generator that reads it has started.
    return open(source, encoding="utf-8"), True  # noqa: SIM115


def iter_trec_run(
    source: PathLike | IO[str],
    *,
    tie: str = COMPETITION,
    depth: int | None = None,
    name: str | None = None,
) -> Iterator[tuple[str, Run]]:
    """Yield ``(query_id, Run)`` for each query block in a TREC run file.

    Lines are ``qid Q0 docid rank score tag``. The score column is used, not the
    rank column, because the rank column was produced by whatever tie policy the
    upstream tool had and this is the one place you can still correct it.
    """
    handle, owned = _open(source)
    if name is None:
        name = getattr(handle, "name", "run")
        name = Path(str(name)).stem
    try:
        seen: set = set()
        current: str | None = None
        buffer: list = []
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 5:
                raise TrecFormatError(
                    f"line {lineno}: expected 'qid Q0 docid rank score tag', got {line!r}"
                )
            qid, _, doc_id, _, score = parts[0], parts[1], parts[2], parts[3], parts[4]
            try:
                value = float(score)
            except ValueError as exc:
                raise TrecFormatError(
                    f"line {lineno}: score column {score!r} is not a number"
                ) from exc
            if qid != current:
                if current is not None:
                    yield current, Run.from_scores(name, buffer, tie=tie, depth=depth)
                    seen.add(current)
                if qid in seen:
                    raise TrecFormatError(
                        f"line {lineno}: query {qid!r} reappears after its block ended; "
                        "this reader streams and needs the file grouped by query"
                    )
                current, buffer = qid, []
            buffer.append((doc_id, value))
        if current is not None:
            yield current, Run.from_scores(name, buffer, tie=tie, depth=depth)
    finally:
        if owned:
            handle.close()


def read_trec_run(
    source: PathLike | IO[str],
    *,
    tie: str = COMPETITION,
    depth: int | None = None,
    name: str | None = None,
) -> dict:
    """Eager `iter_trec_run`. Fine for a test collection, not for production logs."""
    return dict(iter_trec_run(source, tie=tie, depth=depth, name=name))


def read_qrels(source: PathLike | IO[str]) -> dict:
    """Read ``qid 0 docid grade`` into ``{qid: {docid: grade}}``.

    Grades of 0 are kept rather than dropped. They are judgements too, and nDCG
    needs to know the difference between "judged irrelevant" and "never looked
    at" even though the formula then treats them the same.
    """
    handle, owned = _open(source)
    try:
        qrels: dict = {}
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 4:
                raise TrecFormatError(
                    f"line {lineno}: expected 'qid 0 docid grade', got {line!r}"
                )
            qid, _, doc_id, grade = parts[0], parts[1], parts[2], parts[3]
            try:
                qrels.setdefault(qid, {})[doc_id] = int(grade)
            except ValueError as exc:
                raise TrecFormatError(
                    f"line {lineno}: grade column {grade!r} is not an integer"
                ) from exc
        return qrels
    finally:
        if owned:
            handle.close()


def write_trec_run(
    destination: PathLike | IO[str], lines: Iterable[str]
) -> int:
    """Write run lines, returning how many were written."""
    handle, owned = (
        (destination, False) if hasattr(destination, "write")
        else (open(destination, "w", encoding="utf-8"), True)  # noqa: SIM115
    )
    try:
        count = 0
        for line in lines:
            handle.write(line + "\n")  # type: ignore[union-attr]
            count += 1
        return count
    finally:
        if owned:
            handle.close()  # type: ignore[union-attr]
