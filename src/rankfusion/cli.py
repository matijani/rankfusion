"""Command line front end: fuse run files, or sweep a parameter over them.

Two subcommands, because those are the two things I actually do at a terminal.
Everything else belongs in a script that imports the library.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .batch import BatchFuser
from .fusion import DEFAULT_K, fuse
from .metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from .ranking import COMPETITION, ORDINAL, FusionError
from .trec import read_qrels, read_trec_run


def _run_name(path: Path, taken: set) -> str:
    name = path.stem or path.name
    if name in taken:
        suffix = 2
        while f"{name}-{suffix}" in taken:
            suffix += 1
        name = f"{name}-{suffix}"
    taken.add(name)
    return name


def _load(paths: Sequence[str], depth: int | None, tie: str) -> tuple[dict, list]:
    """Load run files into ``({query_id: {run_name: Run}}, names in file order)``.

    File order, not sorted order. ``--weights 0.8,0.2`` has to mean the first
    file you typed, or the flag is a trap.
    """
    taken: set = set()
    names: list = []
    by_query: dict = {}
    for raw in paths:
        path = Path(raw)
        name = _run_name(path, taken)
        names.append(name)
        for query_id, run in read_trec_run(path, tie=tie, depth=depth, name=name).items():
            by_query.setdefault(query_id, {})[name] = run
    return by_query, names


def _parse_weights(spec: str | None, names: Sequence[str]) -> dict | None:
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != len(names):
        raise FusionError(
            f"got {len(parts)} weights for {len(names)} run files; give one per file "
            "in the order you listed them"
        )
    return {name: float(part) for name, part in zip(names, parts, strict=True)}


def _fuse_kwargs(args, names: Sequence[str]) -> dict:
    return {
        "k": args.k,
        "weights": _parse_weights(args.weights, names),
        "depth": args.depth,
        "top_k": args.top_k,
        "normalize": not args.no_normalize,
        "min_score": args.min_score,
        "on_missing": args.on_missing,
    }


def _cmd_fuse(args) -> int:
    by_query, names = _load(args.runs, args.depth, args.tie)
    if not by_query:
        print("no queries found in those run files", file=sys.stderr)
        return 1
    kwargs = _fuse_kwargs(args, names)

    if args.jsonl:
        def handle(_query_id, runs):
            fused = fuse(runs, **kwargs)
            return {"results": [{"doc_id": d, "score": s} for d, s in fused.top(args.top_k or 10)]}

        with BatchFuser(args.jsonl, resume=not args.no_resume) as batch:
            stats = batch.run(sorted(by_query.items()), handle)
        print(str(stats), file=sys.stderr)
        return 0

    # Kept open across the loop on purpose: one handle, one flush, and stdout
    # when no path was given.
    out = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout  # noqa: SIM115
    try:
        for query_id, runs in sorted(by_query.items()):
            fused = fuse(runs, **kwargs)
            for line in fused.to_trec_lines(query_id, tag=args.tag):
                out.write(line + "\n")
    finally:
        if args.output:
            out.close()
    return 0


def _evaluate(by_query: dict, qrels: dict, kwargs: dict, at: int) -> dict:
    recalls, ndcgs, rrs, judged = [], [], [], 0
    for query_id, runs in by_query.items():
        judgements = qrels.get(query_id)
        if not judgements:
            continue
        judged += 1
        relevant = {d for d, g in judgements.items() if g > 0}
        fused = fuse(runs, **kwargs)
        recalls.append(recall_at_k(fused.ranked, relevant, at))
        ndcgs.append(ndcg_at_k(fused.ranked, judgements, at))
        rrs.append(reciprocal_rank(fused.ranked, relevant))
    if not judged:
        raise FusionError("no query in the run files has any judgement in the qrels")
    return {
        "queries": judged,
        f"recall@{at}": sum(recalls) / judged,
        f"ndcg@{at}": sum(ndcgs) / judged,
        "mrr": sum(rrs) / judged,
    }


def _cmd_sweep(args) -> int:
    by_query, names = _load(
        args.runs, None if args.param == "depth" else args.depth, args.tie
    )
    qrels = read_qrels(args.qrels)
    values = [int(v.strip()) for v in args.values.split(",") if v.strip()]

    header_written = False
    for value in values:
        kwargs = _fuse_kwargs(args, names)
        kwargs[args.param] = value
        row = _evaluate(by_query, qrels, kwargs, args.at)
        if not header_written:
            print(args.param + "," + ",".join(k for k in row))
            header_written = True
        cells = [str(value)] + [
            str(v) if isinstance(v, int) else f"{v:.4f}" for v in row.values()
        ]
        print(",".join(cells))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rankfusion", description="fuse ranked lists with weighted RRF"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("runs", nargs="+", help="TREC run files, one per retriever")
        p.add_argument("--k", type=int, default=DEFAULT_K, help="RRF k constant")
        p.add_argument("--weights", help="comma separated, one per run file, in order")
        p.add_argument("--depth", type=int, default=1000, help="truncate each run first")
        p.add_argument("--top-k", dest="top_k", type=int, help="keep only this many rows")
        p.add_argument("--min-score", dest="min_score", type=float, default=0.0)
        p.add_argument("--no-normalize", dest="no_normalize", action="store_true")
        p.add_argument("--tie", choices=[COMPETITION, ORDINAL], default=COMPETITION)
        p.add_argument(
            "--on-missing", dest="on_missing", choices=["raise", "skip"], default="raise"
        )

    f = sub.add_parser("fuse", help="fuse run files into one ranking")
    common(f)
    f.add_argument("-o", "--output", help="write TREC run here instead of stdout")
    f.add_argument("--tag", default="rankfusion", help="run tag in the output")
    f.add_argument("--jsonl", help="write resumable JSONL here instead of a TREC run")
    f.add_argument("--no-resume", action="store_true", help="start the JSONL over")
    f.set_defaults(func=_cmd_fuse)

    s = sub.add_parser("sweep", help="sweep one parameter and print a CSV")
    common(s)
    s.add_argument("--qrels", required=True, help="TREC qrels file")
    s.add_argument("--param", choices=["k", "depth", "top_k"], default="k")
    s.add_argument("--values", default="0,1,5,10,20,60,100,300,1000")
    s.add_argument("--at", type=int, default=10, help="cut-off for recall and nDCG")
    s.set_defaults(func=_cmd_sweep)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except FusionError as exc:
        print(f"rankfusion: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
