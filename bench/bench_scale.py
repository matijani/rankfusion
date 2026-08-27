"""What fusion costs when the lists are not two hundred long.

The interesting question is not how fast RRF is; it is arithmetic and it is
fast. The question is what happens to memory. Fusing two lists of a million ids
builds a dictionary with up to two million string keys, and between the ids
themselves, the per-run rank maps and the fused map, the measurement below
lands near half a gigabyte. It scales linearly, so it is the number that
decides whether a re-ranking job fits on the box, and the mode that ignores
input size entirely is the only one that survives being wrong about it.

Three shapes are measured, all doing the same fusion:

``sort``
    the naive path: fuse everything, sort the whole result.
``heap top_k=10``
    same fusion, `heapq` selection instead of a full sort. Cheaper in time,
    identical in memory, because the dictionary is the cost, not the sort.
``stream depth=200``
    ids arrive from a generator and each list is truncated at 200 before
    fusing. Peak memory stops depending on the input size at all, which is the
    only one of the three that survives an input ten times larger than planned.

Peak is measured with `tracemalloc`, which counts Python allocations only and
adds overhead to the timings; the ids_per_sec column is measured in a second,
untraced pass.

    python bench/bench_scale.py
"""

from __future__ import annotations

import time
import tracemalloc

from harness import write_csv
from rankfusion import Run, fuse

SIZES = [10_000, 100_000, 1_000_000]


def _visual(size: int):
    """Lazy id stream. Never materialised, so the stream mode means something."""
    return (f"doc-{i:09d}" for i in range(size))


def _lexical(size: int):
    """Half these ids are the visual run's, interleaved.

    Interleaved rather than offset by half the length, so the overlap holds at
    any truncation depth. Shifting the whole stream would give the truncated
    mode two disjoint lists and a memory figure that flattered itself.
    """
    return (
        f"doc-{i:09d}" if i % 2 == 0 else f"doc-{size + i:09d}"
        for i in range(size)
    )


def _eager(size: int) -> dict:
    return {
        "visual": Run.from_ranking("visual", _visual(size)),
        "lexical": Run.from_ranking("lexical", _lexical(size)),
    }


def _lazy(size: int) -> dict:
    return {"visual": _visual(size), "lexical": _lexical(size)}


MODES = [
    ("sort", lambda size: fuse(_eager(size)), lambda size: 2 * size),
    ("heap top_k=10", lambda size: fuse(_eager(size), top_k=10), lambda size: 2 * size),
    (
        "stream depth=200",
        lambda size: fuse(_lazy(size), depth=200, top_k=10),
        lambda size: 2 * min(size, 200),
    ),
]


def main() -> None:
    rows = []
    for size in SIZES:
        for label, call, consumed in MODES:
            tracemalloc.start()
            fused = call(size)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            del fused

            started = time.perf_counter()
            fused = call(size)
            elapsed = time.perf_counter() - started

            rows.append(
                {
                    "ids_per_run": size,
                    "mode": label,
                    "ids_read": consumed(size),
                    "seconds": round(elapsed, 4),
                    "ids_per_sec": int(consumed(size) / elapsed) if elapsed else 0,
                    "peak_mb": round(peak / 1024 / 1024, 1),
                    "fused_docs": len(fused.scores),
                }
            )
            del fused
    write_csv("scale.csv", rows)


if __name__ == "__main__":
    main()
