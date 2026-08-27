# rank fusion, measured

Two identical searches were returning the same photos in a different order, and
nothing upstream was random. This repository is what came out of the two days it
took to find out why, plus the sweeps I should have run years earlier: what the
RRF `k` constant does to recall, how deep you actually need to fetch, and what
an absolute score threshold does to you when the configuration moves.

`rankfusion` is a dependency-free implementation of weighted reciprocal rank
fusion with the failure modes handled in code rather than described in a
comment. The benchmarks that produced every number below are in `bench/` and run
in under a minute.

## install

Not on PyPI. Clone it, or point pip at the repository:

```
git clone https://github.com/matijani/rankfusion
cd rankfusion
pip install -e ".[dev]"
```

Python 3.10 or newer, no third-party dependencies.

## the smallest thing that runs

```python
from rankfusion import Run, fuse

runs = [
    Run.from_scores("visual", [("photo-1", 0.31), ("photo-2", 0.305), ("photo-3", 0.305)]),
    Run.from_ranking("lexical", ["photo-3", "photo-9", "photo-1"]),
]
weights = {"visual": 0.8, "lexical": 0.2}

for doc_id, score in fuse(runs, weights=weights, top_k=3).top(3):
    print(doc_id, round(score, 4))

print(fuse(runs, weights=weights).explain("photo-3"))
```

```
photo-1 0.9937
photo-3 0.9871
photo-2 0.7871
photo-3: fused #2 score=0.987097 ranks(visual=2, lexical=1)
```

Scores land in (0, 1] because normalising is the default; the reason is further
down. `explain(...)` and `contributions(...)` exist because the question you
actually get asked is never "what is the ranking", it is "why is that one
third".

There is a command line for TREC run files:

```
rankfusion fuse visual.run lexical.run --weights 0.8,0.2 --depth 200 -o fused.run
rankfusion sweep visual.run lexical.run --qrels qrels.txt --param k --values 0,20,60,200
```

## the bug

Reloading a search page sometimes reshuffled the first row of results. Same
query, cache off, static index, deterministic embeddings, pure-arithmetic
fusion. It reproduced perhaps one time in five and never on my machine.

What was happening: a large contrastive image encoder puts its entire top 200
inside a couple of hundredths of cosine, the API rounded scores for the wire,
and the vector store returned equal-scoring documents in whatever order its
segments answered in. Ranking those with a plain enumerate turned an arbitrary
emission order into distinct ranks, distinct ranks into distinct RRF
contributions, and an invisible tie into a visible reorder.

`bench/bench_ties.py` takes the same lists, shuffles the tied groups two
different ways, and asks whether the fused top 10 comes out the same. 200
queries per row:

| scores rounded to | distinct scores in the visual top 200 | largest tied group | top-10 order changed | top-10 set changed |
|---|---|---|---|---|
| not rounded | 200.0 | 1.0 | 0.0% | 0.0% |
| 4 decimals | 111.2 | 6.2 | 17.5% | 3.0% |
| 3 decimals | 25.0 | 27.9 | 78.0% | 31.5% |
| 2 decimals | 3.9 | 151.7 | 100.0% | 94.0% |

Those are the ordinal-ranking rows. Under competition ranking, where documents
sharing a score share the best rank of their group, every one of those figures
is 0.0% at every precision. That is the whole fix, and it is the default:
`ranks_from_scores(...)` uses competition ranking, and the final ordering breaks
remaining ties by document id so the output does not depend on which retriever
answered first.

The compression matters as much as the rounding. The text side of the same
query, whose scores span a much wider range, still had 128 distinct values in
its top 200 at three decimals. It was the image encoder that tied out first, and
that is exactly the retriever whose scores you are least tempted to look at.

## k=60 is not a default, it is a coupling

Everyone uses `k=60`. It is one line of one 2009 paper. `bench/bench_k.py`
sweeps it against 500 simulated queries.

| k | recall@10, equal weights | recall@10, 0.8/0.2 |
|---|---|---|
| 0 | 0.1985 | 0.2154 |
| 10 | 0.2130 | 0.2203 |
| 20 | **0.2209** | 0.2232 |
| 60 | 0.2059 | **0.2326** |
| 100 | 0.2010 | 0.2334 |
| 200 | 0.1981 | 0.2146 |
| 1000 | 0.1931 | 0.2010 |

The stronger retriever alone scores 0.2108; the weaker one scores 0.1051.

Those column means each carry a standard error of about 0.003, which is large
enough to swallow most of the differences in the table. So the comparisons that
matter are done paired, query by query, where the query-to-query variance
cancels:

| comparison | recall@10 delta | paired se | sigmas | queries affected |
|---|---|---|---|---|
| rrf w=1:1, k=60, against the stronger retriever alone | -0.0049 | 0.0031 | 1.6 | 388 / 500 |
| rrf w=1:1, k=20, against the stronger retriever alone | +0.0101 | 0.0027 | 3.7 | 373 / 500 |
| rrf w=0.8/0.2, k=60, against the stronger retriever alone | +0.0218 | 0.0017 | 12.5 | 315 / 500 |
| rrf w=0.8/0.2, k=60, against rrf w=1:1, k=60 | +0.0266 | 0.0027 | 9.8 | 382 / 500 |

The first row is the one to sit with. At equal weights and the canonical k, the
fusion is indistinguishable from just using the better retriever and ignoring
the other one — 1.6 sigma, slightly negative — while rewriting the results of
388 queries out of 500. You paid for a second retrieval, you changed almost
every result page, and you got nothing. Moving k to 20 turns that into a real
if modest gain.

The second thing: the best k moves from 20 to somewhere between 60 and 100 when
the weights change from 1:1 to 4:1, and the weighting is worth several times
what the k choice is worth (+0.0266 against +0.0101). Raising k is a second,
quieter way of giving the weaker retriever more say, so tuning the two
independently means chasing your own tail. Tune the weights first, then k, then
stop.

The sanity row in the CSV: 0.5/0.5 produces results identical to 1:1 to the last
decimal. Only the ratio of the weights does anything, so if you turned the
weights down and nothing changed, that is why.

## how deep to fetch

`prefetch_limit` decides what every query costs, and I had never seen it
measured. `bench/bench_depth.py`, at 0.8/0.2 weights:

| depth | recall@10 at k=20 | recall@10 at k=60 |
|---|---|---|
| 10 | 0.2114 | 0.2114 |
| 50 | 0.2217 | 0.2286 |
| 200 | 0.2232 | 0.2326 |
| 1000 | 0.2226 | 0.2334 |

Paired again, because this is a spending decision and the differences are small:

| comparison | recall@10 delta | paired se | sigmas | queries affected |
|---|---|---|---|---|
| depth 1000 against 200, k=60 | +0.0008 | 0.0008 | 1.0 | 108 / 500 |
| depth 200 against 50, k=60 | +0.0040 | 0.0011 | 3.6 | 164 / 500 |
| depth 50 against 10, k=60 | +0.0172 | 0.0016 | 11.0 | 277 / 500 |
| depth 1000 against 200, k=20 | -0.0006 | 0.0003 | 2.0 | 16 / 500 |

Going from 200 to 1000 is five times the payload off the vector store and five
times the fusion work, on every query, for one sigma. At k=20 it is very
slightly negative. Going from 50 to 200 is real but costs four times the
payload for 0.004 recall, so that one is an actual trade rather than an obvious
win. Below 50 the curve falls off properly and you should not be there.

Two hundred is where I left it. The useful part is not the number, it is that
the number saturates: past a certain depth the extra candidates are ranked low
enough by both retrievers that fusion has already decided, and everything after
that point is bandwidth.

The k interaction shows up here too. The deeper you fetch, the more a large k
hurts, because a large k flattens the contribution curve until a document at
rank 800 votes with nearly the weight of one at rank 80.

## absolute score thresholds do not survive anything

Every search stack has a line that drops results below a score. Raw RRF scores
have a ceiling: the weights added up, divided by `k + 1`. So that threshold
means a different thing for every k and every weight vector.
`bench/bench_threshold.py` tunes one cut-off to keep about 10 results per query
at k=60 with equal weights, then holds it fixed while the configuration moves:

| configuration | results kept, raw cut | results kept, normalised cut |
|---|---|---|
| k=60, w=1:1 (tuned here) | 9.6 | 9.6 |
| k=20, w=1:1 | 68.5 | 2.9 |
| k=200, w=1:1 | 0.0 | 29.4 |
| k=60, w=0.8/0.2 | 0.0 | 27.6 |
| k=60, w=0.8/0.2, one retriever down | 0.0 | 45.4 |
| k=60, w=1:1, one retriever down | 0.0 | 45.4 |

Four of those raw-cut rows return nothing at all. The retriever-down row is the
one that ruins a weekend: the tuned threshold sits above the highest score the
surviving configuration can produce, so every query returns zero results and the
logs show a healthy service answering quickly.

Normalising by the ceiling does not make the threshold portable — it still
drifts by a factor of fifteen across that table, because changing k changes the
shape of the score distribution and not only its scale. What it does buy is
that nothing ever silently empties, and that the last two rows are identical:
dropping a failed retriever and renormalising the surviving weights produce
exactly the same normalised scores, so the missing-retriever policy stops being
a decision anyone can get wrong. Retune the cut when you change k. Never change
the weights, or lose a retriever, without normalising first.

## what I tried that did not work

Adding rescaled scores instead of ranks. It has a real advantage: it keeps the
magnitude of a match, where RRF only hears "you put it first". `bench/bench_linear.py`
compares them across 500 queries, and includes a column where one document in the
image run is given a score far above the rest — a near-duplicate of the query
image, which every stock library is full of.

| method | recall@10 | top-10 kept after one outlier |
|---|---|---|
| rrf, k=60 | 0.2326 | 1.00 |
| linear, min-max | 0.2276 | 0.27 |
| linear, z-score | 0.2210 | 0.74 |
| linear, raw scores | 0.1791 | 0.99 |

Paired, RRF beats min-max by 0.0050 recall at 4.2 sigma, z-score by 0.0115, and
raw scores by 0.0534. So the average-case advantage over min-max is real, and it
is also small enough that I would not have rewritten a working pipeline for it.

The second column is why I switched. Min and max are order statistics of
whatever came back, so one strong document compresses the rest of that
retriever's opinion towards zero and 73% of the top 10 changes. An offline
evaluation of the average case barely sees this, because it is a per-query
failure and the queries without a near-duplicate dilute it away.

RRF scores 1.00 there by construction: a monotone change to one score cannot
change any rank. That is the trade, stated honestly — you give up the ability to
express "this match is much better than that one" and you get an invariant to
every rescaling, quantisation and outlier the upstream can throw at you.

The other reason I stopped: after min-max, an absent document scores 0, and 0 is
the score of the worst candidate that *was* returned, not of "we did not look".
RRF has the same structural problem and bounds it, because the contribution it
misses is at most `w/(k+depth)` and k is a knob.

Raw scores with no rescaling at all are in the table because somebody always
asks. The retriever with the wider numeric range wins every tie-break and the
result is worse than either retriever alone.

## at scale

`bench/bench_scale.py`, fusing two runs on one core:

| ids per run | mode | seconds | peak memory | fused documents |
|---|---|---|---|---|
| 10k | sort | 0.013 | 5.0 MB | 15k |
| 100k | sort | 0.163 | 53.2 MB | 150k |
| 1M | sort | 2.47 | 540.6 MB | 1.5M |
| 1M | heap, top_k=10 | 2.15 | 435.7 MB | 1.5M |
| 1M | streamed, depth=200 | 0.0003 | 0.1 MB | 300 |

The timings move by a fifth or so between runs on the same machine and will look
different on yours; the memory column is stable and is the one that matters.

The dictionary is the cost, not the sort. A million ids per run is half a
gigabyte before you have stored anything interesting, and it grows linearly, so
the input that is ten times bigger than you planned for takes five gigabytes and
the box dies. `top_k` uses a heap and saves about a fifth of that, which is not
enough to save you.

What is enough is `depth`. Passing generators instead of lists and setting a
depth means `fuse(...)` reads exactly that many ids from each run and stops, so
peak memory stops depending on the input size at all. `iter_trec_run(...)` and
`Run.from_ranking(...)` are both lazy for the same reason: a 30 GB run file
should cost you the memory of one query, and `truncate(...)` on an
already-materialised run is the fallback, not the plan.

For jobs long enough to be interrupted, `BatchFuser` appends one JSON record per
query and treats the output file as its own checkpoint, so there is no state
file to fall out of sync with the results. The part that needed care is the last
line: a process killed mid-write leaves a truncated record, and a prefix of JSON
can parse into something that looks complete. `recover(...)` finds the last line
that ended with a newline *and* parsed *and* carried a query id, truncates
there, and the restart redoes exactly one query. A handler that raises is
recorded and skipped rather than marked done, so a rerun picks it up.

## caveats

Five of the six benchmarks run against a simulator, described in
`bench/README.md`, not a test collection. The absolute recall figures therefore
mean nothing on their own; what transfers is the shape of each curve and the
sign of each difference, which follow from the arithmetic rather than from the
data. The tie result is not a modelling artefact — it is arithmetic, and it
reproduces on any collection whose scores are rounded. `bench_scale.py` uses no
simulation at all.

If you have real run files, `rankfusion sweep` runs the same sweeps against
them, and I would trust that over anything here.

## what I build, what I publish

I build search infrastructure: a stock image search engine doing hybrid
retrieval over tens of millions of images, which is where all of the above came
from. Most of my time goes on the unglamorous half of that — indexing
throughput, quota accounting, the difference between a p50 and a p99, and
whatever is currently returning the wrong photo.

What I publish is the part that generalises. If something cost me two days and
had no good answer online, it ends up here with the benchmark that settles it.
That is the whole editorial policy: no wrappers, no tutorials, nothing I have
not run in anger.

## licence

MIT.
