# Clawmarc at Scale — engineering integration handoff (2026-12-02)

Proposed additive branch: `feature/at-scale-optimization`. Based on the supplied
upstream archive at commit `b3c9b8d60b73de6fdbd4b756b434f8015c25b128`.

The opt-in code under `reference/at_scale/` ports the S4/A07 and A08 exact
engineering kernels. The five producer files in the original repository match
the pinned A07 research sources; none is modified. See
[`reference/at_scale/README.md`](../reference/at_scale/README.md) for APIs, data
manifest formats, test commands, limitations and the exact source provenance.
The new scripts under `reference/scripts/` are explicit, portable entry points
for batch minting, index construction and retrieval. The root offline test
`test_at_scale.py` follows the existing repository's root test convention.

## Evidence boundaries

The prior independently audited experiments measured: constructor-only model
reuse; streaming lexical construction; native FP16 vector access and cached
norms; cross-profile lexical deduplication; lossless row-gap/TF compression;
predecoded resident postings; exact sparse BM25 accumulation; and exact
bounded result construction. In B2 the shared compressed lexical layout was
46.79% smaller than the original separate lexical layouts. The paired A08.5a
mean MIXED retrieval latency was 80.75 ms dense versus 15.12 ms sparse
(5.34x speedup). A08.5b bounded ranking reduced mean MIXED latency by 9.41%
relative to its contemporaneous exhaustive comparator. These are historical
component-level measurements, not timings of this new port. Bounded results
are optional; exhaustive rankings remain the research reference. No claim of
universal floating-point vector equality or semantic relevance is made.

The local integration checks verified original C reference cards; synthetic
model-reuse card/sidecar byte parity across all three profiles; codec and tie
checks; sparse/dense/scalar BM25 parity; and a genuine Pilot A regression of
398 cards, historical posting/map hashes, 159,200 exact candidate scores and
2,400 boundary certificates across both multilingual routes. There was no new
real model inference or held-out access. The port has not been timed at B2 or
on Jetson; formal academic approval is not implied. Original pinned runners
and evidence remain in the separate research handoff. No corpus, models,
query data, test partitions or generated indexes are included in this branch.
