"""Regressions for the mintkit review fixes of 2026-11-28 (see Blackboard/archive/CLAUDE_mintkit_review_fixes_20261128.md)."""

import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from mintkit import _ref
from mintkit.benchmark import _sweep
from mintkit.checkpoint import Journal
from mintkit.chunking import _TokenMapper, _TokenUnit, _pack_units, parse_chunker, plan_with_chunker, split_sentences
from mintkit.cli import _parser, _saved_settings, main
from mintkit.models import ModelSpec
from mintkit.retrieve.matrix import write_strided


def test_journal_rows_keep_each_documents_token_counts(tmp_path, capsys, monkeypatch, fake_model):
    # #1: finish() used the enclosing loop's last index, so every row got the last document's counts.
    monkeypatch.setattr(ModelSpec, "load", lambda self, *_args, **_kwargs: fake_model(dimensions=self.dim))
    source = tmp_path / "corpus"
    source.mkdir()
    for index in range(4):
        (source / f"{index}.txt").write_text("word " * (index + 1), encoding="utf-8")
    assert main([
        "mint", f"folder:{source}", "--models", "bge", "--sort-window", "4", "--max-inflight", "4",
        "--issued-unix", "1782071790", "--quiet", "--no-direct-ids", "--keep-checkpoints",
        "--runs-dir", str(tmp_path / "runs"),
    ]) == 0
    run = Path(capsys.readouterr().out.strip())
    rows = list(Journal(run / ".checkpoints" / "bge").rows())
    assert sorted(row["tokens"] for row in rows) == [1, 2, 3, 4]


def test_saved_boolean_optional_flags_stay_booleans():
    # #2: --embed-title defaults to None, so false used to become the truthy string "False".
    _, mint = _parser()
    assert _saved_settings(mint, {"embed_title": False}, manifest=False) == {"embed_title": False}
    with pytest.raises(ValueError, match="true or false"):
        _saved_settings(mint, {"embed_title": "no"}, manifest=False)


@pytest.mark.parametrize("invocation", [
    ["mint", "--resume=/tmp/run", "--quiet"],
    ["mint", "--resume", "/tmp/run", "--quiet"],
])
def test_resume_rejects_extra_arguments(invocation, capsys):
    # #10: the old length check let "--resume=DIR --quiet" through.
    with pytest.raises(SystemExit):
        main(invocation)
    assert "by itself" in capsys.readouterr().err


def test_resume_accepts_a_path_containing_equals(tmp_path, capsys):
    # #10: "=" in the run directory used to trip the standalone check before the run was even read.
    with pytest.raises(SystemExit):
        main(["mint", "--resume", str(tmp_path / "a=b" / "run")])
    error = capsys.readouterr().err
    assert "by itself" not in error and "manifest.json" in error


def test_bench_sweep_allows_zero_worker_processes():
    # #12
    assert list(_sweep(["sign_procs=0,2"])) == [{"sign_procs": 0}, {"sign_procs": 2}]
    with pytest.raises(ValueError):
        list(_sweep(["batch_chunks=0"]))


def test_sentence_splitting_is_linear_on_long_blocks():
    # #4: each candidate period re-scanned the whole prefix.
    block = " ".join(f"Sentence {i} is here. Dr. Smith met J. Doe in the U.S. today." for i in range(2000))
    started = time.perf_counter()
    spans = split_sentences(block)
    assert time.perf_counter() - started < 1.0
    assert len(spans) == 4000
    assert block[spans[1][0]:spans[1][1]] == "Dr. Smith met J. Doe in the U.S. today."


def test_overlap_chunks_respect_min_tokens():
    # #7: min_tokens was only applied without overlap.
    units = [_TokenUnit(start, end, "body", (), start, end) for start, end in [(0, 4), (4, 8), (8, 12), (12, 13)]]
    chunker = parse_chunker("para:12,min_tokens=9,overlap=1")
    chunks = _pack_units(units, chunker)
    assert [sum(unit.tokens for unit in chunk) for chunk in chunks] == [12, 9]
    assert chunks[1][0] is units[1]


def test_collapsed_heading_keeps_its_section_start():
    # #8: a heading that snapped to zero tokens dropped its new_section flag.
    text = "aaaa Head bbbb"
    mapper = _TokenMapper(text, [(0, 9), (10, 14)], 0, list(range(len(text))))
    spans = [(0, 4, "body", (), False, False), (5, 9, "heading", ("Head",), False, True),
             (10, 14, "body", ("Head",), False, False)]
    units = mapper.partition_spans(spans, 0, 2)
    assert len(units) < len(spans)  # something collapsed
    assert any(unit.new_section for unit in units)


class _WordTokenizer:
    is_fast = True
    model_max_length = 512

    def __call__(self, text, *, add_special_tokens=False, return_offsets_mapping=False, truncation=False):
        matches = list(re.finditer(r"\S+", text))
        result = {"input_ids": [10 + i for i in range(len(matches))]}
        if return_offsets_mapping:
            result["offset_mapping"] = [(m.start(), m.end()) for m in matches]
        return result

    def decode(self, ids, **_kwargs):
        return " ".join(map(str, ids))


def test_nfd_text_keeps_paragraph_structure():
    # #3: prepare_card NFC-normalizes extracted_text but not the preimage, so NFD input lost its structure.
    from tests.test_chunking import _make_prepared

    paragraphs = [f"Paragraph {i} mentions café and résumé here." for i in range(6)]
    nfc = _make_prepared("\n\n".join(paragraphs))
    nfd = _make_prepared(unicodedata.normalize("NFD", "\n\n".join(paragraphs)))
    assert nfd.preimage != nfd.extracted_text.replace("\n\n", " ")  # the mismatch the fix handles
    chunker = parse_chunker("para:8")
    plans = [plan_with_chunker(prep, _WordTokenizer(), chunker) for prep in (nfc, nfd)]
    assert [chunk.token_start for chunk in plans[1].chunks] == [chunk.token_start for chunk in plans[0].chunks]
    assert len(plans[1].chunks) == 6
    assert [chunk.char_span for chunk in plans[1].chunks] == [chunk.char_span for chunk in plans[0].chunks]


def test_strided_matrix_holds_vectors_wider_than_a_card(tmp_path):
    # #9: jina-v4's native 2048 dimensions do not fit a card arena.
    matrix = np.random.default_rng(0).standard_normal((5, 2048)).astype(np.float32)
    assert 2048 * 2 > _ref.ARENA_BYTES
    rows = write_strided(tmp_path / "wide.strided", matrix)
    np.testing.assert_array_equal(np.asarray(rows, dtype=np.float32), matrix.astype(np.float16).astype(np.float32))
