"""Tests for chunkers, rule-based segmentation, overlap, weights=new, and pipeline integration."""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from pathlib import Path

import numpy as np
import pytest
import zstandard

from mintkit import _ref
from mintkit.checkpoint import Journal
from mintkit.chunking import (
    SPLITTER_VERSION,
    model_body_limit,
    parse_chunker,
    parse_chunkers,
    plan_with_chunker,
    segment_blocks,
    split_sentences,
    unwrap_layout_text,
)
from mintkit.cli import main
from mintkit.models import MODELS, ModelSpec
from mintkit.reductions import parse_reductions


# ---------------------------------------------------------------------------
# Fast fake tokenizers (WordPiece-style, SentencePiece-style, merged-token)
# ---------------------------------------------------------------------------

class FastFakeTokenizer:
    """Fast tokenizer supporting WordPiece, SentencePiece leading-space, or merged-punct offsets."""

    is_fast = True
    model_max_length = 512
    pad_token_id = 0
    model_input_names = ("input_ids", "attention_mask")

    def __init__(self, *, style: str = "wordpiece", model_max_length: int = 512):
        self.style = style
        self.model_max_length = model_max_length

    def _tokenize(self, text: str) -> tuple[list[int], list[tuple[int, int]], list[str]]:
        if self.style == "merged_dot":
            # Merges ".Next" (no space) into a single token to exercise boundary shifts.
            pattern = re.compile(r"\.[A-Za-z]+|[A-Za-z0-9]+|[^\sA-Za-z0-9]")
        elif self.style == "sentencepiece":
            pattern = re.compile(r" ?\S+")
        else:
            pattern = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")
        tokens, offsets, pieces = [], [], []
        for m in pattern.finditer(text):
            piece = m.group(0)
            # Stable positive token id per piece
            tok_id = (sum((i + 1) * ord(ch) for i, ch in enumerate(piece)) % 30_000) + 10
            tokens.append(tok_id)
            offsets.append((m.start(), m.end()))
            pieces.append(piece)
        return tokens, offsets, pieces

    def __call__(self, text: str, *, add_special_tokens: bool = True, return_offsets_mapping: bool = False, truncation: bool = False):
        ids, offsets, _ = self._tokenize(text)
        if add_special_tokens:
            ids = [101, *ids, 102]
            offsets = [(0, 0), *offsets, (0, 0)]
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def encode(self, text: str, *, add_special_tokens: bool = False):
        ids, _, _ = self._tokenize(text)
        return [101, *ids, 102] if add_special_tokens else ids

    def decode(self, token_ids, *, skip_special_tokens: bool = True, clean_up_tokenization_spaces: bool = False):
        return " ".join(str(t) for t in token_ids)


class FastFakeModel:
    def __init__(self, dimensions: int = 384, max_seq_length: int = 512, style: str = "wordpiece"):
        self.tokenizer = FastFakeTokenizer(style=style, model_max_length=max_seq_length)
        self.dimensions = dimensions
        self.max_seq_length = max_seq_length

    def encode(self, texts, *, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        import hashlib

        vectors = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
            vec = np.random.default_rng(seed).standard_normal(self.dimensions, dtype=np.float32)
            if normalize_embeddings:
                vec /= np.linalg.norm(vec)
            vectors.append(vec)
        return np.stack(vectors)


def _make_prepared(text: str, *, title: str | None = None, handler: str = "utf8-text", embed_title: bool = True):
    parser = argparse.ArgumentParser()
    _ref.add_run_options(parser)
    args = parser.parse_args([])
    args.title = ""
    args.abstract = ""
    args.keywords = ""
    args.classification = ""
    args.sequence = 1
    prep = _ref.prepare_card(
        text.encode("utf-8"), "doc.txt", args, mime="text/plain",
        dataset_title=title, synthetic_title="doc 1",
    )
    if handler != prep.handler:
        prep.handler = handler
    if not embed_title and prep.title_source == "dataset":
        prep.title_source = "dataset-unembedded"
        prep.preimage = _ref.embedding_source_text(prep.segments, prep.full_text, include_title=False)
    return prep


def _read_shard_metas(directory: Path) -> list[dict]:
    metas = []
    for path in sorted(directory.glob("shard-*.meta.jsonl.zst")):
        with zstandard.ZstdDecompressor().stream_reader(path.open("rb")) as stream:
            metas.extend(json.loads(line) for line in io.TextIOWrapper(stream, encoding="utf-8"))
    return metas


# ---------------------------------------------------------------------------
# 1. Registry & validation tests
# ---------------------------------------------------------------------------

def test_chunker_spec_parsing_and_validation():
    f0 = parse_chunker("fixed:480")
    assert f0.spec == "fixed:480"
    assert f0.is_plain_fixed and f0.is_default_for(480)
    assert f0.splitter_version is None

    f_ov = parse_chunker("fixed:480,overlap=64")
    assert f_ov.spec == "fixed:480,overlap=64"
    assert not f_ov.is_plain_fixed
    assert f_ov.label.startswith("fixed480-") and len(f_ov.label.split("-")[1]) == 6

    s1 = parse_chunker("sent:480,overlap=1")
    assert s1.splitter_version == SPLITTER_VERSION
    assert s1.canonical["splitter_version"] == SPLITTER_VERSION

    p1 = parse_chunker("para:480,min_tokens=32,overlap=1,title=own,para_style=layout")
    assert p1.min_tokens == 32 and p1.overlap == 1 and p1.title == "own" and p1.para_style == "layout"

    h1 = parse_chunker("heading:1024,overlap=64,overlap_unit=tok")
    assert h1.name == "heading" and h1.overlap_unit == "tok"

    # Deduplication by canonical hash
    deduped = parse_chunkers(["fixed:480", "fixed:480,overlap=0,title=merge"])
    assert len(deduped) == 1

    # Validation errors
    for bad in (
        "unknown:480",
        "fixed:0",
        "fixed:480,overlap=480",
        "fixed:480,min_tokens=10",
        "fixed:480,para_style=layout",
        "fixed:480,overlap_unit=unit",
        "sent:480,title=bad",
        "para:480,min_tokens=500",
        "para:480,para_style=bogus",
        "para:480,overlap=1,overlap=2",
        "sent:480,overlap=500,overlap_unit=tok",
    ):
        with pytest.raises(ValueError):
            parse_chunker(bad)


def test_slow_tokenizer_rejected_for_structural_but_works_for_fixed(fake_model):
    model = fake_model()
    prep = _make_prepared("One two three four five six seven eight nine ten.")
    plan = plan_with_chunker(prep, model.tokenizer, parse_chunker("fixed:4,overlap=1"))
    assert [(c.token_start, c.token_end) for c in plan.chunks] == [(0, 4), (3, 7), (6, 10)]

    for spec in ("sent:4", "para:4", "heading:4", "fixed:4,title=own"):
        with pytest.raises(ValueError, match="fast tokenizer"):
            plan_with_chunker(prep, model.tokenizer, parse_chunker(spec))


def test_model_body_limit_supports_long_context_models():
    long_model = FastFakeModel(max_seq_length=8192)
    assert model_body_limit(long_model, MODELS["bge-m3"]) == 8190
    # e5 has doc_prefix="passage: " (2 tokens in FastFakeTokenizer: "passage" + ":")
    e5_model = FastFakeModel(max_seq_length=512)
    assert model_body_limit(e5_model, MODELS["e5"]) == 512 - 2 - 2

    prep = _make_prepared("word " * 20)
    with pytest.raises(ValueError, match="exceeding model limit"):
        plan_with_chunker(prep, e5_model.tokenizer, parse_chunker("fixed:600"), model_limit=508)


# ---------------------------------------------------------------------------
# 2. Splitter & segmenter fixtures (§4)
# ---------------------------------------------------------------------------

def test_sentence_splitter_fixtures():
    # Abbreviations, initials, decimals, quotes, numbered lists
    text = (
        'Dr. J. Smith visited the U.S. Corp. at 3.14 p.m. for e.g. testing. '
        'He said "Wait for No. 5!" Then Mr. A. B. Jones replied, "Okay." '
        'Finally, v2.1 vs. v1.0 passed.'
    )
    sents = [text[s:e] for s, e in split_sentences(text)]
    assert sents == [
        'Dr. J. Smith visited the U.S. Corp. at 3.14 p.m. for e.g. testing.',
        'He said "Wait for No. 5!"',
        'Then Mr. A. B. Jones replied, "Okay."',
        'Finally, v2.1 vs. v1.0 passed.',
    ]

    # Numbered list items should not split right after "1." / "2."
    numbered = "1. First item in list.\n2. Second item in list."
    nsents = [numbered[s:e] for s, e in split_sentences(numbered)]
    assert nsents == ["1. First item in list.", "2. Second item in list."]

    # CJK without whitespace after full stops
    cjk = "これは最初の文です。これは二番目の文です！質問ですか？最後の文。"
    csents = [cjk[s:e] for s, e in split_sentences(cjk)]
    assert csents == [
        "これは最初の文です。",
        "これは二番目の文です！",
        "質問ですか？",
        "最後の文。",
    ]


def test_segmenter_crlf_mldr_headings_and_code_blocks():
    # CRLF paragraphs + MLDR heading attached to paragraph + code/list block
    doc = (
        "Early life\r\n"
        "She was born in 1920 and studied mathematics. Her work was widely cited.\r\n\r\n"
        "if (day == SUNDAY)\r\n"
        "{\r\n"
        "    rest();\r\n"
        "}\r\n"
        "return 0;\r\n\r\n"
        "Later career\r\n"
        "She published twenty papers before retiring in 1985."
    )
    units = segment_blocks(doc, para_style="blank_line")
    kinds = [(u.kind, u.section_path, u.attach_next) for u in units]
    assert kinds == [
        ("heading", ("Early life",), True),
        ("body", ("Early life",), False),
        ("list", ("Early life",), False),
        ("heading", ("Later career",), True),
        ("body", ("Later career",), False),
    ]

    # Ensure a cut never strands an MLDR heading at the end of the previous chunk
    prep = _make_prepared(doc)
    tok = FastFakeTokenizer()
    plan = plan_with_chunker(prep, tok, parse_chunker("para:22"))
    for chunk in plan.chunks:
        assert not chunk.text.strip().endswith("Early life")
        assert not chunk.text.strip().endswith("Later career")


def test_pdftotext_layout_unwrapping_and_heading_chunker():
    pdf_text = (
        "1. Introduction\n\n"
        "This is a hard-wrapped para-\ngraph from pdftotext that spans\nmultiple lines. "
        "Here is a sec-\nond sentence.\n\n"
        "2. Methods\n\n"
        "We evaluated two approaches."
    )
    assert "paragraph" in unwrap_layout_text(pdf_text)
    assert "second sentence." in unwrap_layout_text(pdf_text)

    prep = _make_prepared(pdf_text, handler="pdftotext")
    tok = FastFakeTokenizer()
    plan = plan_with_chunker(prep, tok, parse_chunker("heading:200"))
    # Section-aware heading chunker puts section 1 and section 2 in separate chunks
    assert len(plan.chunks) == 2
    assert plan.chunks[0].section_path == ("1. Introduction",)
    assert plan.chunks[1].section_path == ("2. Methods",)


# ---------------------------------------------------------------------------
# 3. Property tests over random documents and every chunker (§4)
# ---------------------------------------------------------------------------

def _random_doc(rng: random.Random) -> str:
    vocab = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "theta", "lambda", "omega", "sigma"]
    paras = []
    for p in range(rng.randint(3, 8)):
        lines = []
        if rng.random() < 0.4:
            lines.append(f"Section {p} Topic")
        sents = []
        for _ in range(rng.randint(2, 6)):
            words = [rng.choice(vocab) for _ in range(rng.randint(3, 12))]
            words[0] = words[0].capitalize()
            sents.append(" ".join(words) + rng.choice([".", "!", "?"]))
        lines.append(" ".join(sents))
        paras.append("\n".join(lines))
    return "\n\n".join(paras)


@pytest.mark.parametrize("style", ["wordpiece", "sentencepiece"])
@pytest.mark.parametrize("spec", [
    "fixed:24",
    "fixed:24,overlap=6",
    "fixed:24,title=own",
    "fixed:24,title=none",
    "sent:24",
    "sent:24,overlap=1",
    "sent:24,overlap=8,overlap_unit=tok",
    "sent:24,min_tokens=8",
    "para:32",
    "para:32,min_tokens=10",
    "para:32,overlap=1",
    "para:32,title=own",
    "heading:32",
    "heading:32,overlap=1",
])
def test_chunker_invariants_over_random_docs(style, spec):
    rng = random.Random(20261127)
    tok = FastFakeTokenizer(style=style)
    chunker = parse_chunker(spec)

    for idx in range(15):
        text = _random_doc(rng)
        prep = _make_prepared(text, title=f"Doc Title {idx}")
        total_tokens = len(tok.encode(prep.preimage, add_special_tokens=False))
        plan = plan_with_chunker(prep, tok, chunker)

        assert plan.chunks, "Plan must emit at least one chunk"
        # 1. Every chunk <= N tokens
        for chunk in plan.chunks:
            assert 0 < (chunk.token_end - chunk.token_start) <= chunker.max_tokens

        # 2. Coverage without overlap
        if chunker.overlap == 0:
            if chunker.title in {"merge", "own"}:
                assert plan.chunks[0].token_start == 0
                assert plan.chunks[-1].token_end == total_tokens
            else:
                assert plan.chunks[0].token_start > 0
                assert plan.chunks[-1].token_end == total_tokens
            for prev, cur in zip(plan.chunks, plan.chunks[1:]):
                assert prev.token_end == cur.token_start, "Non-overlapping chunks must partition tokens contiguously"
        else:
            # 3. With overlap: strict forward progress & exact fixed overlap
            assert plan.chunks[-1].token_end == total_tokens
            for prev, cur in zip(plan.chunks, plan.chunks[1:]):
                assert cur.token_start > prev.token_start
                assert cur.token_end > prev.token_end
                if chunker.name == "fixed":
                    assert prev.token_end - cur.token_start == chunker.overlap
                else:
                    assert cur.token_start <= prev.token_end


def test_boundary_shifts_and_fallbacks_recorded():
    # Merged ".Next" token forces a boundary shift
    prep = _make_prepared("First sentence end.Next sentence starts here.")
    tok = FastFakeTokenizer(style="merged_dot")
    # Put a space after '.'? No, test explicit "end.Next" via paragraph newline isn't merged unless no space;
    # here preimage has "end.Next" as a single word, and two sentences won't split without space,
    # so test with a CJK boundary that merges in a custom tokenizer.
    class MergingTokenizer(FastFakeTokenizer):
        def _tokenize(self, text):
            # Intentionally create a single token spanning across the boundary between "one." and "Two"
            idx = text.find("one.")
            assert idx >= 0
            # Token 0: "Sentence", Token 1: "one. Two" (straddles start of "Two"), Token 2: "more."
            pieces = [(0, idx - 1), (idx, idx + 8), (idx + 9, len(text))]
            return [10, 11, 12], pieces, [text[a:b] for a, b in pieces]

    prep_shift = _make_prepared("Sentence one. Two more.")
    plan_shift = plan_with_chunker(prep_shift, MergingTokenizer(), parse_chunker("sent:10"))
    assert plan_shift.boundary_shifts >= 1

    # Oversized paragraph falls back to sentences, oversized sentence falls back to fixed windows
    long_para = " ".join(f"word{i}" for i in range(40)) + "."
    prep_fb = _make_prepared(long_para)
    plan_fb = plan_with_chunker(prep_fb, FastFakeTokenizer(), parse_chunker("para:10"))
    assert plan_fb.fallbacks.get("para_to_sent", 0) == 1
    assert plan_fb.fallbacks.get("sent_to_fixed", 0) == 1
    assert all(c <= 10 for c in plan_fb.token_counts)


# ---------------------------------------------------------------------------
# 4. mean_tokw:weights=new (§3.5)
# ---------------------------------------------------------------------------

def test_mean_tokw_weights_new_vs_tokens():
    default_tokw, new_tokw = parse_reductions(["mean_tokw", "mean_tokw:weights=new"])
    assert default_tokw.canonical == {"name": "mean_tokw", "version": 1}
    assert new_tokw.canonical == {"name": "mean_tokw", "version": 1, "weights": "new"}
    assert default_tokw.label != new_tokw.label
    # weights=tokens dedupes with bare mean_tokw
    assert parse_reductions(["mean_tokw:weights=tokens"])[0].label == default_tokw.label

    v0 = np.array([1.0, 0.0], dtype=np.float32)
    v1 = np.array([0.0, 1.0], dtype=np.float32)
    chunks = np.stack([v0, v1])
    # Overlap of 40 tokens: chunk 0 = [0, 100), chunk 1 = [60, 120) -> counts [100, 60], new [100, 20]
    spans = [(0, 100), (60, 120)]
    counts = [100, 60]
    r_tokens = default_tokw.reduce(chunks, counts, spans=spans)
    r_new = new_tokw.reduce(chunks, counts, spans=spans)
    expected_tokens = np.array([100.0, 60.0], dtype=np.float32)
    expected_tokens /= np.linalg.norm(expected_tokens)
    expected_new = np.array([100.0, 20.0], dtype=np.float32)
    expected_new /= np.linalg.norm(expected_new)
    np.testing.assert_allclose(r_tokens, expected_tokens, atol=1e-6)
    np.testing.assert_allclose(r_new, expected_new, atol=1e-6)

    # Without overlap, both match identically
    non_ov_spans = [(0, 100), (100, 160)]
    np.testing.assert_allclose(
        default_tokw.reduce(chunks, counts, spans=non_ov_spans),
        new_tokw.reduce(chunks, counts, spans=non_ov_spans),
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# 5. Pipeline integration: byte-identical default, multi-chunker, reduce, replay, resume (§4)
# ---------------------------------------------------------------------------

def _make_corpus(tmp_path: Path) -> Path:
    source = tmp_path / "corpus"
    source.mkdir()
    for idx in range(5):
        body = (
            f"Overview {idx}\n"
            f"This is the first paragraph of document {idx}. It has multiple sentences for testing! "
            f"Dr. Smith checked item {idx}.1 carefully.\n\n"
            f"Details {idx}\n"
            + " ".join(f"Token{idx}_{j}." for j in range(18))
        )
        (source / f"{idx}.txt").write_text(body, encoding="utf-8")
    return source


def test_fixed_default_is_byte_identical_and_multi_chunker_pipeline(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ModelSpec, "load", lambda self, *_a, **_kw: FastFakeModel(dimensions=self.dim))
    source = _make_corpus(tmp_path)
    base_opts = [
        "mint", f"folder:{source}", "--models", "bge", "--device", "cpu",
        "--sort-window", "2", "--max-inflight", "4", "--batch-chunks", "4",
        "--issued-unix", "1782071790", "--quiet", "--no-direct-ids",
    ]

    # Omitted --chunkers vs explicit --chunkers fixed:480 -> byte-identical cards and sidecars
    assert main([*base_opts, "--runs-dir", str(tmp_path / "default")]) == 0
    default_run = Path(capsys.readouterr().out.strip())
    assert main([*base_opts, "--chunkers", "fixed:480", "--runs-dir", str(tmp_path / "explicit")]) == 0
    explicit_run = Path(capsys.readouterr().out.strip())
    default_shards = sorted((default_run / "cards").rglob("shard-*"))
    assert default_shards
    for shard in default_shards:
        assert (explicit_run / shard.relative_to(default_run)).read_bytes() == shard.read_bytes()

    # Multi-chunker run with cache + reductions + verify + inspect + export + reduce
    multi_opts = [
        *base_opts,
        "--chunkers", "fixed:480", "fixed:20,overlap=5", "sent:20,overlap=1", "para:24,min_tokens=8",
        "--reductions", "mean_tokw", "mean_tokw:weights=new",
        "--keep-chunk-vectors",
    ]
    assert main([*multi_opts, "--runs-dir", str(tmp_path / "multi")]) == 0
    multi_run = Path(capsys.readouterr().out.strip())
    assert main(["verify", str(multi_run)]) == 0
    assert "Verified 40 cards" in capsys.readouterr().out

    # Check layout: fixed:480 uses legacy path; others use <chunker>/<reduction>
    run_manifest = json.loads((multi_run / "manifest.json").read_text(encoding="utf-8"))
    red_keys = set(run_manifest["outputs"]["bge"]["reductions"])
    assert any("/" not in k for k in red_keys)
    assert sum("/" in k for k in red_keys) == 6  # 3 non-default chunkers x 2 reductions

    # Check sidecar policy.chunking on a structural chunker
    sent_chunker = parse_chunker("sent:20,overlap=1")
    mean_tokw = parse_reductions(["mean_tokw"])[0]
    metas = _read_shard_metas(multi_run / "cards" / "bge" / sent_chunker.label / mean_tokw.label)
    assert metas
    chunking_meta = metas[0]["policy"]["chunking"]
    assert chunking_meta["spec"] == "sent:20,overlap=1"
    assert chunking_meta["sha256"] == sent_chunker.sha256
    assert chunking_meta["splitter_version"] == SPLITTER_VERSION
    assert "sent:20,overlap=1" in metas[0]["policy"]["pooling"]

    # Process pools (--prep-procs and --sign-procs) produce byte-identical shards
    assert main([*multi_opts, "--prep-procs", "2", "--sign-procs", "2", "--runs-dir", str(tmp_path / "procs")]) == 0
    procs_run = Path(capsys.readouterr().out.strip())
    for shard in sorted((multi_run / "cards").rglob("shard-*.cxcc")):
        assert (procs_run / shard.relative_to(multi_run)).read_bytes() == shard.read_bytes()

    # mintkit reduce replays cached spans & chunker specs without loading the model
    def fail_load(*_a, **_kw):
        pytest.fail("reduce must use cached chunks")

    monkeypatch.setattr(ModelSpec, "load", fail_load)
    assert main(["reduce", str(multi_run), "--reductions", "mean", "ema:alpha=0.4"]) == 0
    assert main(["verify", str(multi_run)]) == 0
    mean_red = parse_reductions(["mean"])[0]
    replayed_metas = _read_shard_metas(multi_run / "cards" / "bge" / sent_chunker.label / mean_red.label)
    assert replayed_metas[0]["policy"]["chunking"]["spec"] == "sent:20,overlap=1"
    assert replayed_metas[0]["policy"]["chunking"]["sha256"] == sent_chunker.sha256

    # export & inspect with --chunker filter
    assert main(["export", str(multi_run), "--chunker", "sent:20,overlap=1"]) == 0
    capsys.readouterr()
    assert main(["inspect", str(multi_run), "--chunker", "sent:20,overlap=1", "--card", "0"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert len(inspected["card_id"]) == 64 and inspected["embedding_profile_id"] == 1


def test_ctxprefix_rejected_for_non_plain_fixed_chunkers(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ModelSpec, "load", lambda self, *_a, **_kw: FastFakeModel(dimensions=self.dim))
    source = _make_corpus(tmp_path)
    for spec in ("sent:480", "para:480", "fixed:480,overlap=64"):
        with pytest.raises(SystemExit, match="1"):
            main([
                "mint", f"folder:{source}", "--models", "bge", "--device", "cpu", "--no-direct-ids",
                "--chunkers", spec, "--reductions", "ctxprefix", "--runs-dir", str(tmp_path / "bad"),
            ])
        assert "ctxprefix" in capsys.readouterr().err


def test_replay_and_resume_reject_different_chunker(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ModelSpec, "load", lambda self, *_a, **_kw: FastFakeModel(dimensions=self.dim))
    source = _make_corpus(tmp_path)
    opts = [
        "mint", f"folder:{source}", "--models", "bge", "--device", "cpu",
        "--sort-window", "2", "--max-inflight", "4", "--batch-chunks", "4",
        "--issued-unix", "1782071790", "--quiet", "--no-direct-ids",
        "--chunkers", "para:24,overlap=1",
    ]
    assert main([*opts, "--runs-dir", str(tmp_path / "first")]) == 0
    first = Path(capsys.readouterr().out.strip())

    # Replay with different chunker must fail
    with pytest.raises(SystemExit, match="1"):
        main([
            "mint", "--config", str(first / "manifest.json"),
            "--chunkers", "sent:24", "--runs-dir", str(tmp_path / "mismatch"),
        ])
    assert "Chunkers" in capsys.readouterr().err

    # Replay with same manifest succeeds byte-identically
    assert main(["mint", "--config", str(first / "manifest.json"), "--runs-dir", str(tmp_path / "replay")]) == 0
    replay = Path(capsys.readouterr().out.strip())
    for shard in sorted((first / "cards").rglob("shard-*")):
        assert (replay / shard.relative_to(first)).read_bytes() == shard.read_bytes()

    # Interrupted run -> tamper manifest chunkers -> resume must reject mismatch
    commit = Journal.commit

    def interrupt(self, identity, rows):
        if len(self.windows) == 1:
            raise KeyboardInterrupt
        return commit(self, identity, rows)

    with monkeypatch.context() as scope:
        scope.setattr(Journal, "commit", interrupt)
        with pytest.raises(SystemExit, match="130"):
            main([*opts, "--runs-dir", str(tmp_path / "interrupted")])
    pending, = (tmp_path / "interrupted").glob("*/manifest.json")
    # Tampering chunkers in the pending manifest or resuming with mismatched chunkers fails cleanly
    saved_manifest = json.loads(pending.read_text(encoding="utf-8"))
    bad_args = argparse.Namespace(**(
        saved_manifest["config"] | {"chunkers": ["sent:24"], "runs_dir": Path(saved_manifest["config"]["runs_dir"])}
    ))
    with pytest.raises(ValueError, match="Chunkers"):
        from mintkit.pipeline import run_serial
        from mintkit.sources import load_source

        run_serial(
            load_source(f"folder:{source}"), bad_args, {"bge": MODELS["bge"]},
            ["python", "-m", "mintkit"], parse_reductions(["mean_tokw"]),
            chunkers=parse_chunkers(["sent:24"]), resume_dir=pending.parent, previous=saved_manifest,
        )
    # Valid resume succeeds
    assert main(["mint", "--resume", str(pending.parent)]) == 0


# ---------------------------------------------------------------------------
# 6. Direct-ids vs encode equivalence on structural chunks with real tokenizer (§4)
# ---------------------------------------------------------------------------

@pytest.mark.model
def test_direct_ids_matches_encode_on_structural_chunks(tmp_path, capsys):
    pytest.importorskip("sentence_transformers")
    source = _make_corpus(tmp_path)
    base = [
        "mint", f"folder:{source}", "--models", "bge", "--device", "cpu", "--precision", "fp32",
        "--chunkers", "sent:32,overlap=1", "para:48,min_tokens=8",
        "--issued-unix", "1782071790", "--quiet",
    ]
    assert main([*base, "--direct-ids", "--runs-dir", str(tmp_path / "direct")]) == 0
    direct_run = Path(capsys.readouterr().out.strip())
    assert main([*base, "--no-direct-ids", "--runs-dir", str(tmp_path / "encode")]) == 0
    encode_run = Path(capsys.readouterr().out.strip())

    for spec in ("sent:32,overlap=1", "para:48,min_tokens=8"):
        label = parse_chunker(spec).label
        red = parse_reductions(["mean_tokw"])[0].label
        v_direct = np.load(direct_run / "vectors" / "bge" / label / red / "docs.f32.npy")
        v_encode = np.load(encode_run / "vectors" / "bge" / label / red / "docs.f32.npy")
        cosines = np.sum(v_direct * v_encode, axis=1)
        assert float(cosines.min()) >= 0.99999, f"{spec}: min cosine {cosines.min()}"
