"""Weighted reciprocal rank fusion that survives contact with production.

Start with `fuse`. Everything else in here exists because something went wrong
once: `ranks_from_scores` because of ties, `BatchFuser` because of a reboot at
80%, `linear_fuse` because somebody will ask why not just add the scores up.
"""

from .batch import BatchFuser, BatchStats
from .fusion import DEFAULT_K, FusedRun, fuse, linear_fuse
from .metrics import ndcg_at_k, recall_at_k, reciprocal_rank, top_k_overlap
from .ranking import COMPETITION, ORDINAL, FusionError, Run, ranks_from_scores
from .trec import (
    TrecFormatError,
    iter_trec_run,
    read_qrels,
    read_trec_run,
    write_trec_run,
)

__version__ = "0.3.0"

__all__ = [
    "BatchFuser",
    "BatchStats",
    "COMPETITION",
    "DEFAULT_K",
    "FusedRun",
    "FusionError",
    "ORDINAL",
    "Run",
    "TrecFormatError",
    "__version__",
    "fuse",
    "iter_trec_run",
    "linear_fuse",
    "ndcg_at_k",
    "ranks_from_scores",
    "read_qrels",
    "read_trec_run",
    "recall_at_k",
    "reciprocal_rank",
    "top_k_overlap",
    "write_trec_run",
]
