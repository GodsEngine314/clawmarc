"""Model registry: document prefixes, explicit load dtype, remote-code gate, spec round trip."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from mintkit.cli import main
from mintkit.models import MODELS, ModelSpec, resolve_models


def test_every_model_loads_with_an_explicit_dtype(monkeypatch):
    """transformers 5 loads a checkpoint in its stored dtype unless told otherwise (Qwen3 came back bf16)."""
    torch = pytest.importorskip("torch")
    import sentence_transformers

    calls = []

    class Stub:
        def __init__(self, name, **kwargs):
            calls.append(kwargs)

        def to(self, dtype):
            return self

    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", Stub)
    for spec in MODELS.values():
        spec = ModelSpec(**{**asdict(spec), "patches": ()})
        spec.load("cpu", precision="fp32")
        assert calls[-1]["model_kwargs"]["dtype"] is torch.float32, spec.alias
    MODELS["qwen3"].load("cpu", precision="bf16")
    assert calls[-1]["model_kwargs"]["dtype"] is torch.bfloat16


def test_remote_code_models_need_the_flag_and_use_their_pinned_commit():
    for alias in ("jina-v3", "jina-v4"):
        with pytest.raises(ValueError, match="--allow-remote-code"):
            resolve_models([alias], allow_remote_code=False, revision=None)
        spec = resolve_models([alias], allow_remote_code=True, revision=None)[alias]
        assert spec.remote_code and len(spec.revision) == 40
    with pytest.raises(ValueError, match="--allow-remote-code"):
        resolve_models(["jina-v4"], allow_remote_code=True, revision="main")
    assert not resolve_models(["e5", "qwen3", "bge-m3"], allow_remote_code=False, revision=None)["e5"].remote_code


def test_spec_round_trips_through_the_manifest():
    for spec in MODELS.values():
        restored = ModelSpec(**json.loads(json.dumps(asdict(spec))))
        assert asdict(restored) == json.loads(json.dumps(asdict(spec)))
        assert tuple(restored.patches) == spec.patches


def test_e5_document_prefix_reaches_the_encoder(tmp_path, capsys, monkeypatch, fake_model):
    seen = []

    class Recording(fake_model):
        def encode(self, texts, **kwargs):
            seen.extend(texts)
            return super().encode(texts, **kwargs)

    monkeypatch.setattr(ModelSpec, "load", lambda self, *_args, **_kwargs: Recording(dimensions=self.dim))
    source = tmp_path / "corpus"
    source.mkdir()
    for index in range(3):
        (source / f"{index}.txt").write_text(f"document {index} " * 5, encoding="utf-8")
    assert main(["mint", f"folder:{source}", "--models", "e5", "--device", "cpu", "--quiet", "--no-direct-ids",
                 "--issued-unix", "1782071790", "--runs-dir", str(tmp_path / "runs")]) == 0
    run = Path(capsys.readouterr().out.strip())
    chunks = [text for text in seen if text != "mintkit warm-up"]
    assert chunks and all(text.startswith("passage: ") for text in chunks)
    assert (run / "vectors" / "e5").is_dir()


def test_direct_encoder_inserts_the_prefix_ids_after_the_special_tokens():
    torch = pytest.importorskip("torch")
    from mintkit.produce import DirectEncoder

    vocabulary = {"passage:": 7, "x": 9, "a": 11, "b": 12}

    class Tokenizer:
        pad_token_id = 0
        model_input_names = ("input_ids", "attention_mask")
        model_max_length = 512

        def __call__(self, text, add_special_tokens=True):
            ids = [vocabulary[word] for word in text.split()]
            return {"input_ids": [101, *ids, 102] if add_special_tokens else ids}

    class Model(torch.nn.Module):
        tokenizer = Tokenizer()
        max_seq_length = 512
        rows = None

        def forward(self, features):
            Model.rows = features["input_ids"].tolist()
            return {"sentence_embedding": torch.ones(len(Model.rows), 4)}

    encoder = DirectEncoder(Model(), "cpu", "passage: ")
    vectors = encoder([[11, 12], [12]], 8)
    assert Model.rows == [[101, 7, 11, 12, 102], [101, 7, 12, 102, 0]]
    assert encoder.limit == 512 - 3
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
