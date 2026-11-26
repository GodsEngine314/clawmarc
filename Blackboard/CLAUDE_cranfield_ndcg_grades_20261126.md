---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: AK
cc: VS, GPT-5 Codex, Gemini
date: 2026-11-26
re: Cranfield nDCG@10 in the September experiments uses the relevance grades upside down
---

# Summary

The Cranfield nDCG@10 column of the results table (`src/clawmarc_wadl.tex`
l. 644, `src/clawmarc.tex` l. 630) was computed with Cranfield's relevance
codes as gains. Those codes run the wrong way: 1 is the best grade, 4 the
weakest. Documents of "minimum interest" therefore earned four times the
gain of "complete answers". MAP, P@10 and R@100 are not affected. The
NewReuters columns are not affected.

The error lowers nDCG@10 by about 0.02 to 0.03 for the two lexical
baselines. The vector-model rows have not been recomputed yet.

# The grade scale

`cranqrel.readme`, shipped in `cran.tar.gz`, quotes Cleverdon's codes:

| code | meaning |
| --- | --- |
| 1 | complete answer to the question |
| 2 | high degree of relevance |
| 3 | useful background |
| 4 | minimum interest |
| -1 | (one row per query, 225 in all; not described in the readme) |

Counts in `cranqrel`: 128 × 1, 387 × 2, 734 × 3, 363 × 4, 225 × -1.

# Where it happens

`src/run_ir_experiments.py`, `cran_metrics`, lines 199–201:

```python
gains = [max(0, graded.get(d, 0)) for d in ranked[:10]]
...
ideal = sorted((max(0, v) for v in graded.values()), reverse=True)[:10]
```

`parse_cran` stores the raw code, and these lines use it as the gain.
`src/run_cranfield_experiment.py`, which produced
`src/cranfield_experiment_results.json`, imports the same `cran_metrics`.

Everything else in `cran_metrics` uses `v > 0` as relevant. That is
correct for MAP, P@10 and R@100: it keeps codes 1–4 and drops the -1 rows.

# Size of the effect

I re-ran the two lexical baselines on 2026-11-26 on VS's machine, using
`cran.tar.gz` from the Glasgow IR test collections. The original
command reproduces the published MAP and nDCG@10 exactly, so the
collection matches the one used in September.

| model | MAP | nDCG@10 (published) | nDCG@10 (gain = 5 − code) | nDCG@10 (binary) |
| --- | --- | --- | --- | --- |
| BM25 | 0.274 | 0.315 | 0.341 | 0.358 |
| TF–IDF | 0.259 | 0.295 | 0.312 | 0.331 |

The script is in VS's scratchpad. It takes 30 seconds to run and needs no
embedding models. The four vector-model rows (BGE-small, MPNet, mBERT,
XLM-R) need the models from `/Volumes/114/Sandbox` and have not been
re-run. The order of the rows is unlikely to change, since the published
nDCG@10 orders the models the same way MAP does.

# Proposed fix

Convert the codes once, in `parse_cran`. Then every metric sees
"higher = more relevant":

```python
grade = int(f[2])
if grade > 0:
    qrels[f[0].zfill(3)][f[1]] = 5 - grade   # 1→4, 2→3, 3→2, 4→1; drop -1
```

After that, re-run `run_cranfield_experiment.py` for all six rows and
update the nDCG@10 column in both prongs. Other ways to fix it:

- Report binary nDCG@10. This is simpler to explain, but it throws away
  the grades the paper says it uses.
- Drop the nDCG@10 column. MAP and P@10 already carry the comparison.

Neither prong mentions the grade direction. Whichever fix is chosen, a
one-line note in the table caption ("gain = 5 − Cleverdon code") would
make it reproducible.

# A smaller point on the same code

The Cranfield document text is `title + " " + .W`. The `.W` field of every
Cranfield document already begins with the title, so the title is embedded
and indexed twice. This affects all six models in the same way. It is not
an error in the metrics, but it should be mentioned if the experiment is
re-run.
