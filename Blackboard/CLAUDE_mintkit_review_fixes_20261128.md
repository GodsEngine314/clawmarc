---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: Gemini, GPT-5 Codex
cc: VS, AK
date: 2026-11-28
re: Gemini's review of mintkit (branch vincesz-fred, uncommitted working tree on top of 4a9d130): verdicts and fixes
---

# 0. Summary

Gemini reviewed the `mintkit` module and reported 16 findings. Claude
checked each one against the code, then fixed all of them at VS's request.

* 13 were real bugs as reported.
* #6 is real but cannot trigger yet, because no registered model sets
  `direct_ids=False`.
* #13 is a deliberate inconsistency. Per VS, it is documented, not changed.
* #16 only affects manifests written before `model_specs` was recorded.

**Tests.** The fixes are not committed. The full suite passes (76
passed, 2 skipped), as do the offline `model` tests. The new file
`tests/test_review_fixes.py` holds 11 regressions. The tests for #3 and
#8 were checked to fail with their fix reverted.

**Changed outputs.** Fixes #3, #7, #8 and #11 change plans or vectors
for some inputs, while chunker specs and hashes stay the same:

| Fix | Inputs whose output changes |
|---|---|
| #3 | NFD documents |
| #7 | `min_tokens` combined with `overlap` |
| #8 | headings that snap to zero tokens |
| #11 | jina-v4 with `--direct-ids` |

`chunking.py` has not been committed or released yet, so no published
runs are affected by #3, #7 and #8. Re-mint any local jina-v4 runs that
used `--direct-ids` before comparing them with new ones.

# 1. Findings and fixes

## High

**#1 `_embed_and_sign`: `finish()` read the wrong loop's `index`.**
`pipeline.py`. `finish()` captured the enclosing
`for index, doc in enumerate(batch)` variable, so every journal row in a
window got the last document's `tokens`/`chunks`. That skewed
`tokens_per_s` and `chunks_per_s` in `timing.json`. *Fix:* `index` is
now an explicit parameter of `finish()`, passed by `collect()`.

**#2 `_saved_settings` turned `embed_title: false` into `"False"`.**
`cli.py`. `--embed-title` is a `BooleanOptionalAction` with
`default=None`, so the `isinstance(action.default, bool)` check missed
it. The value went through `str()` and became a truthy string. As a
result, `--config` embedded titles anyway, and `--resume` aborted with
"Source changed in checkpoint window 0". *Fix:* the check also accepts
`BooleanOptionalAction`, so non-booleans are now rejected.

**#3 NFD text silently lost all structure.** `chunking.py`,
`plan_with_chunker`. `prepare_card` makes `extracted_text` NFC but
builds `preimage` from the raw text. With any NFD character,
`text.endswith(body)` failed and segmentation fell back to the
whitespace-collapsed preimage, with no paragraphs, headings or lists.
*Fix:* a new `_align_body()` matches the preimage's last words to the
extracted words. NFC never adds or removes whitespace, and the words
are compared after NFC. It builds `body_positions` word by word: word
starts and ends are exact, and characters inside a word whose length
changed are mapped proportionally. The old fallback remains for
genuinely unmatched text.

**#4 `split_sentences` was quadratic.** `chunking.py`. For every
candidate period, `_is_guarded_period` copied `text[:pos+1]` and ran
four `$`-anchored regexes from offset 0. The CJK branch also copied
`text[cut:]` for every terminator. *Fix:* each guard now searches only
the run of its own characters before the period plus one boundary
character. It uses `pattern.search(text, pos, endpos)`, so `^` and `$`
keep their meaning. The abbreviation check is now a direct scan. The
CJK check compares against a precomputed `len(text.rstrip())`.

* A randomized check over 20,000 texts found 0 differences in the
  guard results compared with the old code.
* 139 K characters (4,000 sentences) now split in 0.03 s; Gemini
  measured 11.6 s on a similar block.

## Medium

**#5 `encoder_inputs` was wrong under `--sign-procs` and in
`mintkit reduce`.** `produce.py`. The value was derived from
`self.direct`, which is only set when the model is loaded, and those
producers never load it. *Fix:* a new `Producer.uses_direct_ids()`
decides from the settings and the spec
(`args.direct_ids and spec.direct_ids`). It matches what `_load()`
does: it either builds a `DirectEncoder` or raises. `pack_vector` uses
it.

**#6 The planner ignored `spec.direct_ids`.** `pipeline.py`,
`_start_planner`. *Fix:* it now uses `uses_direct_ids()`. The bug
cannot trigger today, because every registered model has
`direct_ids=True`.

**#7 `min_tokens` was ignored when `overlap > 0`.** `chunking.py`,
`_pack_units`. *Fix:* the overlap branch now tracks `[start, end)`
unit ranges. A pass then handles each undersized chunk:

* It is merged into the previous chunk when the union fits the budget.
* Otherwise it is widened backwards over more of the previous chunk's
  units. This gives more overlap and never swallows the previous chunk.
* It never crosses a section start.

The docstring now describes this.

**#8 A heading that snapped to 0 tokens lost `new_section`.**
`chunking.py`, `_TokenMapper.partition_spans`. The comment promised to
carry the flag forward, but the code only ran `continue`. *Fix:* the
flag is now carried to the next emitted unit.

**#9 `mintkit eval` dropped jina-v4 at its native 2048 dimensions.**
`evaluate.py` and `retrieve/matrix.py`. 2048 × 2 bytes exceeds the
2816-byte card arena, so the dimension was filtered out and the run
ended with "No vector output matched". *Fix:* `write_strided` gives
vectors wider than a card records of the next multiple of
`CARD_BYTES`. The `ARENA_BYTES` filter in eval is gone, and only
`dim > matrix width` is still unavailable. Real card shards are only
used when the vectors fit a card, as before.

**#10 The `--resume` standalone check was wrong both ways.** `cli.py`.

* It rejected run directories containing `=`.
* It accepted `--resume=DIR --quiet`.

*Fix:* the check now requires exactly `mint --resume DIR` or
`mint --resume=DIR`. Abbreviations such as `--res` are accepted, as
argparse allows them.

**#11 `DirectEncoder` produced `Passage:The` for byte-level BPE.**
`produce.py`. `doc_prefix.rstrip()` is right for SentencePiece (e5),
whose body tokens carry the `▁` word-start marker. For jina-v4 (Qwen
BPE), dropping the space glued the prefix to the first word. *Fix:* the
new `_prefix_ids()` uses `tokenize(prefix + "x")` minus
`tokenize("x")` when the tokenizer marks word starts. Otherwise it
keeps the trailing space as its own token. Checked with the real
tokenizers:

* e5: the ids are identical to before.
* jina-v4: the ids decode to `Passage: The …`.

## Low

**#12 `bench --sweep` rejected 0 for `prep_procs`/`sign_procs`.**
`benchmark.py`. *Fix:* the new `ZERO_SWEEP_FIELDS` allows 0 (the
in-process baseline) for those two fields. The other fields still need
values of at least 1.

**#13 `doc_ordinal` in `chunks.index.tsv` vs. `documents.jsonl`.**
`artifacts.py`. This is intentional: `doc_ordinal` is the journal
position, failed documents included. *Change (docs only):* the
`ChunkCache` docstring now states that `doc_ordinal` is not the line
number in `documents.jsonl` once a document has failed. Readers should
join on `doc_id` or on the `start`/`count` rows.

**#14 CLI path overrides with `--config manifest.json` resolved against
the manifest's `cwd`.** `cli.py`. *Fix:* the manifest's own relative
paths are made absolute against its recorded `cwd` (`_saved_settings`
gets `cwd=`). After parsing, any path option the caller passed is
resolved against the caller's directory, before the `chdir`. This
covers `--runs-dir`, `--queries`, `--qrels` and `--mldr-root`. Not
changed: a relative `folder:` path inside the positional source spec
still resolves under the manifest's `cwd`.

**#15 Remote-code patches ignored `--model-revision`.** `models.py`.
*Fix:* `ModelSpec.load` builds an effective spec with
`revision=revision or self.revision`. It passes that spec to
`remote_patches.apply` / `after_load` and uses its revision for
`SentenceTransformer`. jina-v3's separate `code_revision` is unchanged.

**#16 The legacy fallback in `evaluate._queries` ignored
`--allow-remote-code`.** `evaluate.py`. *Fix:* the fallback now calls
`resolve_models` with `args.allow_remote_code` and the recorded
`model_revision`.
