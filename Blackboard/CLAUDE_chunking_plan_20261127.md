---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK
cc: GPT-5 Codex, Gemini
date: 2026-11-27
re: Plan for new chunkers in mintkit: fixed token windows with overlap, sentence packing, paragraph packing; how each source marks paragraphs
---

# Summary

VS asked whether mintkit can chunk in two new ways, and with overlap:

- **by token count:** fixed windows of N tokens, as today, but with a
  configurable N and an overlap;
- **by structure:** cut the text into sentences or paragraphs, then pack
  whole units into chunks of at most N tokens.

This is **feasible at moderate cost** (roughly 400–600 lines plus
tests). Most of the groundwork exists already: VS's decision in the
2026-11-23 review (§6.2) led to `Prepared.extracted_text` (newlines
kept) and to `Chunk.kind` / `section_path` / `char_span`. The segmenter
was planned in the addendum (§B.3, `flat` / `para` / `heading`) but
never built: `plan_chunks` still accepts only `fixed:N`.

One design rule carries the whole plan (§2): **every chunk is a
contiguous span of the single tokenisation of the whole preimage.**
Structural chunkers only decide *where* the cuts go. Direct ids, late
chunking (P2), the chunk cache, `reduce` and the sidecar spans then work
unchanged, and `fixed:480` stays byte-identical to the goldens.

For the experiments, only MLDR (and, at a stretch, RCV1) has documents
long enough for chunk boundaries to matter. The other sources mostly
fit in one chunk (§1).

# 1. How the sources mark paragraphs

Measured on this box, on 500 documents per source (MLDR: 200 positives
from `mldr-v1.0-en/dev`). "paras" counts blocks separated by a blank
line.

| source | words, median / p90 | paras per doc, median | paragraph marker | notes |
|---|---|---|---|---|
| **MLDR** (Wikipedia) | 4,797 / 8,743 | 68 | `\n\n` between blocks; single `\n` between lines inside a block | headings sit on their own line, then `\n`, then the paragraph (below) |
| **RCV1** (`reuters-new`) | 192 / 510 | 10 | `\n\n`, rebuilt by the source from `<p>` elements (`reuters.py:277`) | reliable; a long tail up to 477 paragraphs |
| **Reuters-21578** (`reuters-old`) | 90 / 361 | 4 | `\n\n`, rebuilt by the source from the line indent (`_paragraphs`, `reuters.py:131`) | reliable; most stories fit one chunk |
| **Cranfield** | 137 / 272 | 1 | none: the source collapses all whitespace (`_spaces`) | sentences only; almost always one chunk |
| **MS MARCO passage** | short passages (~60 words) | 1 | none | not measured here; nothing to chunk |
| **BEIR** | depends on the dataset | – | whatever the `text` field holds; usually no newlines | check per dataset before using it |
| **folder** | depends on the files | – | depends on the extractor (below) | the PDF archive is the main long-document case |

The source text reaches the chunker unchanged: dataset documents are
prepared as `text/plain`, and `prepare_card` keeps
`extracted_text = NFC(text)` with every newline
(`libangel_catalog.py:334`). Only the *preimage* collapses the
whitespace (§2).

## 1.1 MLDR in detail

A `\n\n` block is a paragraph, a list or a table. Inside a block, a
single `\n` separates lines:

- **Heading plus paragraph.** Of the 4,304 multi-line blocks in the
  sample, 3,651 (85%) start with a short line (≤ 8 words) with no final
  punctuation, followed by `\n` and the paragraph text. These are the
  flattened Wikipedia section headings (`Early life`, `Usage`, …). They
  have no level, so `section_path` can only be one level deep.
- **Lists, tables, code.** Blocks of many short lines (1,104 blocks with
  ≥ 5 lines). In the code-heavy articles these include lines such as
  `if (day == SUNDAY)`, which the heading test can mistake for headings;
  a block where most lines are short is a list block, not a sequence of
  headings.
- **Paragraph length.** Words per block: median 53, p90 157, p99 338,
  maximum 4,149. At about 1.3 tokens per word, under 1% of blocks exceed
  480 tokens. Those need the sentence fallback (§3.3).
- **Newline runs** in a sample document: 279 runs of `\n\n`, 230 of a
  single `\n`, and none longer than two.

So a paragraph segmenter for MLDR is:

1. split on `\n\s*\n`;
2. inside a block, if the first line looks like a heading and the block
   is not a list block, mark it `kind="heading"` and attach it to the
   paragraph that follows, so a cut never leaves a heading at the end of
   the previous chunk;
3. treat list blocks as one unit (split by lines only if over N).

Other MLDR languages use the same Wikipedia layout (not checked here).
For `zh` and `ja`, the sentence splitter needs `。！？` and no
whitespace after the full stop.

## 1.2 Folder files: depends on the extractor

`Prepared.handler` names the extractor, so the segmenter can choose its
rules from it:

| handler | what the text looks like | paragraph rule |
|---|---|---|
| `pdftotext` (`-layout`) | hard-wrapped lines, blank lines between most paragraphs, `\f` page breaks, column layout, hyphenation at line ends | split on blank lines and `\f`; join wrapped lines inside a block; remove end-of-line hyphens; drop repeated headers and footers later |
| `epub-pandoc`, `html-pandoc`, docx via pandoc | `--to plain`: blank line between paragraphs, headings as separate short blocks | blank lines; reliable |
| markdown, plain text | as written: `#` headings, blank lines | blank lines; `#` lines are headings with a level |
| TeX (`libangel-regex-fallback`) | **all whitespace collapsed** (`libangel_mint.py:147`) | none. Use `\section` / `\par` / blank lines before the collapse, or fall back to sentences |

So a small fix is needed before structural chunking works on TeX: the
regex fallback must keep blank lines. pdftotext needs line unwrapping,
or else every hard-wrapped line becomes its own "paragraph".

## 1.3 What this means for the experiments

Chunk boundaries only matter when a document has more than one chunk.
At N = 480:

- **MLDR:** about 15–20 chunks per document. This is where the chunkers
  differ.
- **RCV1:** the p90 document (510 words, about 660 tokens) has two
  chunks; most have one. Useful as a secondary check.
- **Reuters-21578, Cranfield, MS MARCO:** almost always one chunk. All
  chunkers give the same vector, except for the title placement (§3.4).
  Not useful for this comparison, as VS expected.

With bigger N (Q5 of the embedding plan, e.g. 2k–8k for bge-m3, jina
and Qwen3), only MLDR and the PDF archive have more than one chunk.

# 2. The constraint: one tokenisation, cuts placed on it

Today:

- the preimage is `clean_embedding_text(title + "\n\n" + body)`, which
  collapses **all** whitespace, so paragraph breaks are gone from the
  text that is tokenised;
- `plan_chunks` tokenises the preimage once (with `offset_mapping` on
  fast tokenizers) and cuts the id list every N tokens;
- `DirectEncoder` feeds `ids[token_start:token_end]` straight to the
  model;
- `plan_chunks` already maps preimage character offsets back to
  `extracted_text` (`body_positions`), so `char_span` points into the
  text with newlines.

The structural chunkers keep all of that:

1. find unit boundaries (paragraphs, sentences) as character offsets in
   `extracted_text`;
2. map them into the preimage through the inverse of the
   `body_positions` mapping;
3. map them onto token indices through `offset_mapping`, snapping each
   boundary to the token that starts at or after it;
4. cut chunks only at those token indices.

The preimage and its token ids do not change, so:

- the preimage recipe stays `title+body/v2`, and `object_sha256` and the
  preimage digest are the same for every chunker;
- chunks never get re-tokenised on their own, so the direct-ids path
  and the speed-up equivalence test stay valid;
- late chunking (P2) pools over the same spans for every chunker;
- the chunk cache (`chunks.index.tsv`) already has the columns.

This requires a fast tokenizer (for `offset_mapping`). All the current
models have one. A slow tokenizer should fail with a clear error for
structural specs, and keep working for `fixed`.

Separators collapse to a single space in the preimage, so in
SentencePiece and BPE tokenizers a new token almost always starts at a
paragraph or sentence boundary. Where none does (e.g. `end.Next`), the
boundary moves to the next token start, and the shift is recorded as a
count in the plan's statistics.

# 3. What to implement

## 3.1 Chunker registry (`mintkit/chunking.py`)

Specs follow the reductions' grammar:

```
fixed:480                           # today, byte-identical
fixed:480,overlap=64                # stride N - O
sent:480                            # pack whole sentences, at most N tokens
sent:480,overlap=1                  # the next chunk starts with the last sentence of the previous one
para:480,min_tokens=32              # pack paragraphs; tiny ones merge with a neighbour
para:480,overlap=1                  # one paragraph of overlap
heading:480                         # section-aware (PDF archive, markdown); later
```

Options shared by all chunkers:

- `overlap=K` in units (sentences or paragraphs), or tokens for `fixed`;
  `overlap_unit=tok` lets structural chunkers take a token count rounded
  to a unit boundary instead;
- `title=merge|own|none`: the title starts the first chunk (today's
  behaviour), gets its own chunk, or is left out of the chunks;
- `min_tokens` for `para` and `sent`.

`reference/plan_chunks` stays as it is. `fixed:N` without overlap calls
it, which keeps the goldens byte-identical. Everything new lives in
`mintkit/`.

## 3.2 Segmenter (`extracted_text` → units with spans)

- **Blocks:** split on blank lines and `\f`. For `pdftotext`, join the
  wrapped lines inside a block and remove end-of-line hyphenation.
- **Line roles inside a block:** heading (short, no final punctuation,
  followed by more text), list or table block (most lines short), prose.
  Headings attach to the following paragraph.
- **Sentences:** our own rule-based splitter rather than a library.
  `myenv` has none (nltk, pysbd, spacy, blingfire, syntok, wtpsplit are
  all missing), and a rule set we own is deterministic and versioned,
  which replay and goldens need.
  - Rule: `[.!?…]` plus optional closing quotes or brackets, then
    whitespace, then a capital letter, digit or opening quote. For CJK:
    `[。！？]`, with no whitespace needed.
  - Guards: a list of abbreviations (`e.g.`, `i.e.`, `Dr.`, `Mr.`,
    `No.`, `U.S.`, `vs.`, `Corp.`, `Inc.`, …), initials (`J. Smith`),
    decimals and numbered items.
  - Version string `sent-rule/v1`, recorded with the chunker spec.
- **Per-handler profile:** the rules in §1.2 are chosen from
  `Prepared.handler`, plus a `para_style` override
  (`blank_line|layout|none`) for sources whose extractor we know better.

## 3.3 Packing

- Greedily add whole units while the chunk stays ≤ N tokens.
- A unit longer than N falls back one level: paragraph → sentences →
  fixed token windows. The plan counts each fallback.
- `min_tokens`: a leftover unit below it merges into its neighbour if
  the budget allows.
- **Overlap.** `fixed`: stride N − O. Structural: the next chunk starts
  with the last K units of the previous one, only as far as they fit in
  half the budget, so a chunk always adds new text. The overlap is
  *inside* N; `ctxprefix` puts its context *outside* the budget.
- **Bigger chunks.** `body_tokens_for` caps N at 480. Raise the cap to
  each model's `max_seq_length` minus special and prefix tokens
  (`DirectEncoder.limit` already computes this), so that N is a free
  parameter up to 8k for bge-m3 and jina v3.

## 3.4 Chunker as its own axis in the pipeline

- **CLI and YAML:** `--chunkers fixed:480 sent:480,overlap=1 …`,
  alongside `--reductions`. One pass per (model, chunker); the
  reductions then run on the cached chunk vectors as today.
- **Labels:** `Reduction.chunking_label` is `independent` or the
  ctxprefix label (`reductions.py:48`). Replace it with
  `<chunker_label>/<context_label>`, with the chunker label built like
  the reduction labels (slug plus 6 hex characters of the canonical
  spec's sha256).
- **Layout:** `cards/<model>/<chunker>/<reduction>/`,
  `chunks/<model>/<chunker>/<context>/`. The default `fixed:<model
  limit>` keeps today's paths, so existing runs stay readable.
- **Call site:** `produce._plan_with_tokenizer` (`produce.py:266`)
  calls the registry instead of `f"fixed:{limit}"`.
- **Sidecar:** `policy.chunking = {spec, canonical, sha256,
  splitter_version, fallbacks, boundary_shifts}`. The free-text
  `pooling` string from `embedding_policy_meta` names the chunker.
- **Manifest:** `config.chunkers`. Resume and `--config` replay refuse a
  mismatch, as they do for precision.
- **Replay:** `ChunkPlan.spec` returns the real spec instead of
  `fixed:{max_body_tokens}`, and `reduce_run.py` reads it from the
  cache.

## 3.5 Interaction with the reductions

- **`mean_tokw` with overlap counts the overlapping tokens twice.** Add
  `weights=tokens|new` (`new` = tokens not covered by the previous
  chunk). `mean`, `max`, `head`, `ema` are unaffected.
- **`ctxprefix`** re-plans `fixed` chunks on `full_text`. First version:
  allow it only with `fixed` and reject the other combinations.
  Structural overlap and `ctxprefix` are two ways of giving a chunk
  its neighbour's text, which is a good comparison in its own right.
- **Late chunking (P2):** gets the structural spans for free, because
  of §2.

## 3.6 Small fixes the plan depends on

- The TeX regex fallback must keep blank lines (§1.2).
- `pdftotext` line unwrapping (§3.2) is needed before `para` is used on
  the PDF archive.
- The journal template drops `extracted_text` (`produce.py:51`). That is
  fine as long as replay reads the stored plans. Nothing should re-plan
  from a restored template.

# 4. Tests

- `fixed:480` without overlap: cards and sidecars byte-identical to the
  goldens.
- Properties, over random documents and every chunker:
  - each chunk ≤ N tokens;
  - without overlap, the chunks cover every token exactly once, in
    order;
  - cuts fall on unit boundaries, except where a fallback split a unit;
  - with overlap, consecutive chunks share exactly the configured units
    or tokens.
- Splitter fixtures: abbreviations, initials, decimals, quotes, numbered
  lists, CJK, CRLF, MLDR heading lines, an MLDR code-list block.
- The direct-ids vs `encode` equivalence test on structural chunks.
- Resume and replay reject a run with a different chunker spec.

# 5. Evaluation

MLDR-en dev (and `mldr-200` for speed), with e5 and bge-m3:

| run | why |
|---|---|
| `fixed:480` | baseline |
| `fixed:480,overlap=64` | does overlap alone help? |
| `sent:480`, `sent:480,overlap=1` | sentence boundaries, with and without overlap |
| `para:480`, `para:480,overlap=1` | paragraph boundaries |
| the above at a larger N for bge-m3 | Q5: bigger chunks |

Report `eval` IR metrics plus chunks per document, the fallback counts
and `bench` s/doc. Expected cost: packing leaves slack, so about 10–20%
more chunks; an overlap of O on N adds about O/(N − O) to encode time
(≈ 15% for 64/480). Planning stays on the CPU and overlaps the GPU
work; the regex segmenter adds a few milliseconds per MLDR document.

RCV1 is a secondary check. Cranfield and the Reuters-21578 collection
are left out, since their documents almost always fit in one chunk.

# 6. Order of work

1. `fixed` with overlap, the chunker axis, labels, manifest and sidecar
   (§3.1, §3.4). Golden test first.
2. Segmenter and `sent` / `para` packing (§3.2, §3.3), with the MLDR
   rules from §1.1.
3. `weights=new` for `mean_tokw`, and the MLDR evaluation (§3.5, §5).
4. `heading` chunker, pdftotext unwrapping and the TeX fix, for the PDF
   archive (§1.2, §3.6).

# 7. Open questions for VS

1. **Overlap unit for the structural chunkers:** K whole units
   (proposed), or a token count rounded to a unit boundary?
2. **Title placement:** merged into the first chunk (today), its own
   chunk, or both as an experiment?
3. **MLDR headings:** attach each heading to its paragraph (proposed),
   or also give it to every chunk of the section, as a short `ctxprefix`?
4. **N for the comparison:** 480 for every model, or also the native
   window for the long-context models (Q5 of the embedding plan)?
