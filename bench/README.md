# benchmarks

Six scripts, no dependencies beyond the package itself, each one printing a
table and writing the same table to `results/`. Run any of them directly:

```
python bench/bench_k.py
python bench/bench_depth.py
python bench/bench_ties.py
python bench/bench_threshold.py
python bench/bench_linear.py
python bench/bench_scale.py
```

The whole set takes under a minute on one core. Every number in the top-level
README came from these files, and the CSVs in `results/` are the exact output
committed at the time of writing.

## what is being measured on

Five of the six run against a simulator, `simulate.py`, not a test collection.
That is a real limitation and it is worth being clear about what it does and
does not buy you.

The simulator draws two retrievers with configurable quality, blind spots,
noise correlation and score distribution, then has them rank a pool of 2000
documents of which 25 are relevant. It is a model, so the absolute recall
figures are meaningless in isolation; what it is good for is the *shape* of a
curve and the *sign* of a difference, because those follow from the structure of
the fusion rather than from the data. The tie instability in `bench_ties.py` is
not a modelling artefact at all: it is arithmetic, and it would show up
identically on any collection whose scores are rounded.

`bench_scale.py` uses no simulation. It fuses generated id streams and measures
time and peak allocation, so those numbers are as real as the machine they ran
on and will differ on yours.

If you have real run files, skip the simulator entirely:

```
rankfusion sweep visual.run lexical.run --qrels qrels.txt --param k \
    --values 0,10,20,60,100,200 --weights 0.8,0.2
```

That is the same sweep against your data, and it is the number I would trust
over anything in here.

## the parameters that matter

In `simulate.py`, `separation` is retrieval quality and `blind` is the
probability of missing a relevant document at any depth. `score_rho` and
`blind_rho` control how correlated the two retrievers are, and they are the
parameters to change first if you think the defaults flatter fusion — at
`score_rho=1.0` the second retriever is redundant and fusion cannot help
anybody. `base` and `spread` do nothing to RRF, which is the point, and
everything to `linear_fuse`.

The default scenario rounds scores to four decimal places, which is mild.
`bench_ties.py` sweeps that rounding because it turns out to be the parameter
that decides whether your users see stable results.
