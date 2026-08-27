"""Fusing a few million queries without losing the work when the box reboots.

Sweeping a parameter over a large query set is a job measured in hours, and the
thing that actually happens is that it dies at 80% — OOM killer, a spot instance
reclaimed, somebody pulling a cable. The expensive part is the retrieval that
produced the runs, not the fusion, so restarting from zero is not an option.

`BatchFuser` appends one JSON object per query to an output file and treats that
file as the checkpoint. There is no separate state file to fall out of sync with
the results. On restart it reads what is already there, works out which queries
are done, and skips them.

The part that needs care is the last line. A process killed mid-write leaves a
truncated record, and a naive reader either crashes on it or, worse, parses a
prefix that happens to be valid JSON and marks a query complete when it is not.
`recover` finds the last complete, parseable line and truncates the file there,
so the restart redoes exactly one query.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ranking import FusionError

RECORD = "record"
RAISE = "raise"
ON_ERROR = (RECORD, RAISE)


@dataclass
class BatchStats:
    """What a batch run actually did, including what it refused to do."""

    processed: int = 0
    skipped: int = 0
    failed: int = 0
    recovered_bytes: int = 0
    errors: list = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"processed={self.processed} skipped={self.skipped} "
            f"failed={self.failed} recovered_bytes={self.recovered_bytes}"
        )


class BatchFuser:
    """Append-only, resumable batch writer over a stream of queries.

    ``flush_every`` controls how often the file is flushed and fsynced. It is
    the whole durability knob: a crash costs you at most that many queries of
    work. Setting it to 1 makes every query durable and makes the job roughly an
    order of magnitude slower on spinning or network storage, which is why it
    defaults to 64 rather than to 1.
    """

    def __init__(
        self,
        out_path,
        *,
        resume: bool = True,
        flush_every: int = 64,
        on_error: str = RECORD,
    ) -> None:
        if on_error not in ON_ERROR:
            raise FusionError(f"on_error must be one of {ON_ERROR}, got {on_error!r}")
        if flush_every < 1:
            raise FusionError(f"flush_every must be at least 1, got {flush_every}")
        self.path = Path(out_path)
        self.resume = resume
        self.flush_every = flush_every
        self.on_error = on_error
        self.stats = BatchStats()
        self.completed: set = set()
        self._handle = None
        self._since_flush = 0

    def __enter__(self) -> BatchFuser:
        self.open()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def open(self) -> BatchFuser:
        if self._handle is not None:
            return self
        if self.path.parent and not self.path.parent.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.resume and self.path.exists():
            self.completed, self.stats.recovered_bytes = self.recover(self.path)
        elif self.path.exists():
            self.path.unlink()
        # Long lived by design: the handle is the batch, closed in close().
        self._handle = open(self.path, "a", encoding="utf-8")  # noqa: SIM115
        return self

    def close(self) -> None:
        if self._handle is None:
            return
        self._flush()
        self._handle.close()
        self._handle = None

    @staticmethod
    def recover(path) -> tuple[set, int]:
        """Truncate a partially written file to its last complete record.

        Returns the query ids that survived and how many bytes were dropped.
        A record only counts if its line ended with a newline *and* parses as
        JSON *and* carries a query id; anything else is torn.
        """
        path = Path(path)
        raw = path.read_bytes()
        good_end = 0
        completed: set = set()
        start = 0
        while True:
            newline = raw.find(b"\n", start)
            if newline == -1:
                break
            line = raw[start:newline]
            start = newline + 1
            if not line.strip():
                good_end = start
                continue
            try:
                record = json.loads(line.decode("utf-8"))
                query_id = record["query_id"]
            except (ValueError, KeyError, UnicodeDecodeError):
                break
            completed.add(str(query_id))
            good_end = start
        dropped = len(raw) - good_end
        if dropped:
            with open(path, "r+b") as handle:
                handle.truncate(good_end)
        return completed, dropped

    def write(self, query_id: str, payload: dict) -> None:
        """Append one record. The query id is stamped in, callers cannot forget it."""
        if self._handle is None:
            raise FusionError("BatchFuser is not open; use it as a context manager")
        record = dict(payload)
        record["query_id"] = str(query_id)
        self._handle.write(json.dumps(record, sort_keys=True) + "\n")
        self.completed.add(str(query_id))
        self._since_flush += 1
        if self._since_flush >= self.flush_every:
            self._flush()

    def _flush(self) -> None:
        if self._handle is None:
            return
        self._handle.flush()
        os.fsync(self._handle.fileno())
        self._since_flush = 0

    def run(
        self,
        items: Iterable[tuple[str, Any]],
        handler: Callable[[str, Any], dict],
        *,
        limit: int | None = None,
    ) -> BatchStats:
        """Drive ``handler`` over ``items``, skipping what is already done.

        ``items`` is consumed lazily and never held, so it can be a generator
        over a run file larger than memory. A handler that raises is recorded
        and the batch continues when ``on_error='record'``; the failed query is
        not marked complete, so a later rerun picks it up again.
        """
        if self._handle is None:
            raise FusionError("BatchFuser is not open; use it as a context manager")
        for query_id, item in items:
            query_id = str(query_id)
            if query_id in self.completed:
                self.stats.skipped += 1
                continue
            try:
                payload = handler(query_id, item)
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                if self.on_error == RAISE:
                    raise
                self.stats.failed += 1
                self.stats.errors.append(f"{query_id}: {type(exc).__name__}: {exc}")
                continue
            self.write(query_id, payload)
            self.stats.processed += 1
            if limit is not None and self.stats.processed >= limit:
                break
        self._flush()
        return self.stats
