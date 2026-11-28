---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK
cc: GPT-5 Codex, Gemini
date: 2026-11-28
re: Summary of VS's sessions before mintkit (2026-10-12 – 2026-10-26): MLDR test plan, experiment1, repo walkthrough
sources: Blackboard/archive/CLAUDE_mldr_experiment1_20261015.md, Blackboard/archive/CLAUDE_repo_queries_20261026.md, git history
---

# Summary

VS joined in October. VS's first task was to repeat the paper's
Cranfield/NewReuters evaluation on MLDR, and to learn the repository
along the way.

* **Plan.** A plan for an MLDR evaluation: 1000 documents, about 100
  queries, cards minted with every profile model, timed per phase.
* **experiment1.** 10 MLDR documents × 3 profiles, minted on VS's
  RTX 4060 Ti.
* **Speed.** With the model loaded once, a card takes 0.1–0.25 s. The
  paper's 5.9 s per card is almost all model reloading.
* **Bugs.** Four producer bugs were found. The most serious: MPNet
  (profile 3) cards silently embedded only the first 128 tokens of
  every 480-token chunk.
* **Repo walkthrough.** It answered four questions:
  * what the root `test_*` scripts are;
  * how DCMI classes are assigned;
  * how each input type is minted;
  * how millions of cards could be queried.

  It also found seven more problems.

The full MLDR evaluation was not run in this period. The work it needed
(batched embedding, a phase-split producer, query tooling, bug fixes)
became mintkit (see `SUMMARY_mintkit_20261117-20261128.md`).

# 1. MLDR test plan (2026-10-12)

* **Collection.**
  * MLDR (Shitao/MLDR, English) has exactly one positive document per
    query.
  * 100 train queries plus 900 distractors, reservoir-sampled from
    `corpus.jsonl.gz`. The file starts with the dev/test documents, so
    taking its first lines is not a random sample.
  * Optional second condition: the shipped `negative_passages`, which
    are harder but biased by the retriever that chose them.
  * Seed 20260910, as in the paper.
* **Minting.**
  * Load each model once.
  * Time model load, tokenize/chunk, encode (with CUDA sync) and
    pack/sign separately.
  * Run on CPU fp32 (comparable to the paper's M2) and on CUDA.
* **Evaluation from the cards alone.**
  * Read the f16 vector at `card[0x4c0 : 0x4c0+arena_split]`.
  * BM25/TF-IDF on the full text and on the card text only.
  * With one positive per query, MAP equals MRR and P@10 ≤ 0.1, so
    report MRR@10, nDCG@10 and R@10/100.
* **Contamination.** MLDR appeared in 2024, after all four models were
  trained, so the train queries are usable.

**Batched-embedding design (VS, 2026-10-13).**

* Pool across documents: keep a flat list of `(docid, chunk, weight)`
  and encode it in fixed-size batches.
* Keep a running weighted sum per document, then L2-normalise. Dividing
  by Σw is unnecessary, because the normalisation cancels it.
* Check the batched vectors against the single-document path by cosine,
  because padding changes the floats.

**Orientation answers.**

* `src/run_ir_experiments.py` only embeds. It mints no cards and
  simulates the card's f16 storage by rounding.
* `reference/` is the format: the C header, Python producer, policies
  and C tools. `src/` is the paper and its experiments. Imports go only
  from `src/` to `reference/`.
* `reference/c/` builds one binary that acts as verify, inspect or
  mint depending on the name it is called by.

# 2. experiment1 (2026-10-15)

`experiments/experiment1.py` mints cards for 10 random English MLDR dev
positives with each profile model, through the real producer
(`libangel_catalog.build_card`).

* **Setup.**
  * Seed 20260910.
  * Each model loaded once through a cached `SentenceTransformer`
    factory, with a warm-up encode first.
  * One `encode` call per document; no cross-document batching.
  * Every card read back to check layout, signature, profile and vector
    norm.
* **Runtime.**
  * torch 2.11.0+cu128, sentence-transformers 6.1.0, transformers 5.19.0
    on the RTX 4060 Ti.
  * The paper used torch 2.14 on an M2 CPU, so these numbers are not
    comparable with the paper's.

| model | profile | first load s* | s/card | embed s (10 docs) | pack+sign s (10) | tokens/s |
|---|---|---|---|---|---|---|
| bge-small-en-v1.5 | 1 | 7.1 | 0.134 | 1.19 | 0.15 | 71,116 |
| mBERT cased | 2 | 12.3 | 0.245 | 2.30 | 0.15 | 38,156 |
| multilingual MPNet | 3 | 19.6 | 0.107 | 0.93 | 0.15 | 103,305† |

\* Includes the first download. † Inflated by the MPNet truncation bug
(bug 1 below).

* The documents were 5.6k–14k tokens long (12–30 chunks).
* Embedding is nearly all of the time. Pack, sign and verify take about
  15 ms per card.
* **Commit history.** A broken `.gitignore` negation
  (`! experiments/…`, with a space after the `!`) meant commit `ccf1a1b`
  changed only `.gitignore`. The script was committed later
  (`acae899`, 2026-11-24). The cards and timings exist only on the
  4060 Ti box.

# 3. Repo walkthrough (2026-10-26)

* **Root `test_*` scripts.** They are not unit tests. They are AK's
  one-off benchmarks: bge/mBERT/XLM-R throughput on synthetic or real
  books, and Gemini's pilot. All have hard-coded macOS paths.
* **`arena_class`.**
  * 16–27 = the DCMI types. `build_card` assigns them, first match
    wins:
    1. text extracted → Text (27);
    2. zip → Collection (16);
    3. otherwise by MIME type: StillImage, MovingImage, Sound,
       Dataset, Software, or 0.
  * Event, Image, InteractiveResource, PhysicalObject and Service are
    never assigned.
* **Minting per input type.**
  * Extractors: pdf via `pdftotext -layout`, epub and html via pandoc,
    docx and doc via docx2txt and catdoc, plain text read directly, and
    a TeX extractor.
  * A missing tool silently gives empty text.
  * `allow_ocr` is accepted, but no code path runs OCR.
  * The vector covers the full text: 480-token chunks, token-weighted
    mean, L2, f16. The default profile is mBERT (1536 B).
* **Querying millions of cards.**
  * The card layout allows mmap with a fixed stride: card *i* is at
    `i × 4096`, and its vector at `+0x4c0`.
  * A brute-force scan costs a 4 KB page per 1536 B vector, about 2.7×
    the traffic needed.
  * Unmeasured estimate: 1M cards ≈ 0.2–0.5 s per query from the page
    cache.
  * Recommendation: export a packed vector matrix, header columns and
    an ANN index from the shards, and treat the shards as the source of
    truth.

# 4. Bugs and problems found, and what became of them

| # | finding | status (2026-11-28) |
|---|---|---|
| 1 | MPNet chunks truncated: 480-token chunks, but `max_seq_length` 128 | fixed in mintkit M0 (`body_tokens_for` = min(480, max_seq_length − 2), so MPNet uses 126-token chunks). Raising MPNet's window to 512 is still a decision for VS/AK |
| 2 | `DEFAULT_SCHEMA` resolved to `reference/reference/…`, so the CLI crashed without `--schema` | fixed in M0 |
| 3 | license field limited to 8 bytes (`CC-BY-SA-3.0` raised an error) | the CLI now validates it |
| 4 | model reloaded on every call | fixed: mintkit loads each model once per pass |
| 5 | `test_mint_*` read the wrong sidecar keys (`segments.body`), so keyword search never matched | scripts archived under `bench/legacy/` |
| 6 | `test_mint_and_ir.py` hard-coded a 768 B vector, so it skipped the mBERT cards | archived under `bench/legacy/` |
| 7 | root `test_*` files would be collected by pytest | moved to `bench/legacy/` |
| 8 | hard-coded macOS paths | archived as-is; not meant to run elsewhere |
| 9 | OCR is a policy flag only | open |
| 10 | no query/index tooling | done in mintkit (`export`, `eval`, six backends) |
| 11 | `.gitignore` negation broken, so `experiment1.py` never committed | fixed: `.gitignore` now has `!/experiments/experiment1.py`, and the script was committed on 2026-11-24 (`acae899`). The experiment's cards and results are still not in the repo |

# 5. Archived files covered here

* `CLAUDE_mldr_experiment1_20261015.md`
* `CLAUDE_repo_queries_20261026.md`
