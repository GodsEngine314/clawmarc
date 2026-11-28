"""Minimal compatibility patches for pinned remote-code models under transformers 5.

Each patch is applied before loading, to the class transformers imports from the pinned remote-code commit,
and is recorded by name in ModelSpec.patches (and so in the run manifest).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from sentence_transformers import SentenceTransformer

    from .models import ModelSpec


def _remote_class(reference: str, repo: str, revision: str | None) -> type:
    """Import a class from a model's remote code at a pinned commit.

    Args:
        reference: ``<module>.<class>`` within the repository, optionally
            prefixed with ``<other repo>--`` for code that lives in another repository.
        repo: The model repository (Hub id or local directory).
        revision: The code commit to import from.

    Returns:
        The class, as transformers' dynamic module loader imports it (the same
        object transformers later uses to build the model).
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(reference, repo, code_revision=revision)


def jina_v3_post_init(spec: ModelSpec) -> None:
    """Make jina-v3's XLMRobertaLoRA call ``post_init()``.

    Its ``__init__`` never does, but transformers 5 needs what ``post_init``
    sets up (``all_tied_weights_keys``). The constructor is wrapped once; the
    class is marked so repeated calls do nothing.

    Args:
        spec: The jina-v3 model spec (its ``name`` and ``code_revision`` locate the code).
    """
    cls = _remote_class("jinaai/xlm-roberta-flash-implementation--modeling_lora.XLMRobertaLoRA", spec.name,
                        spec.code_revision)
    if getattr(cls, "_mintkit_post_init", False):
        return
    original = cls.__init__

    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        """Run the original constructor, then post_init() if it was skipped."""
        original(self, *args, **kwargs)
        if not hasattr(self, "all_tied_weights_keys"):
            self.post_init()

    cls.__init__ = __init__
    cls._mintkit_post_init = True


def _default_rope() -> None:
    """Restore ``ROPE_INIT_FUNCTIONS["default"]``, which transformers 5 dropped.

    jina-v4's bundled ``qwen2_5_vl.py`` (written for transformers 4.x) looks
    it up. The restored function uses the original RoPE formula, as
    transformers 5's ``compute_default_rope_parameters`` does. An existing
    entry is left alone.
    """
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    def default(
        config: Any, device: torch.device | str | None = None, seq_len: int | None = None, **kwargs: Any,
    ) -> tuple[torch.Tensor, float]:
        """Compute default RoPE parameters.

        Args:
            config: The model config (``rope_theta`` or ``rope_parameters``,
                ``head_dim`` or hidden size and head count, and optionally
                ``partial_rotary_factor``).
            device: The device for the returned tensor.
            seq_len: Unused; part of the RoPE init function signature.
            **kwargs: Unused.

        Returns:
            The inverse frequencies, shape ``(rotary dim / 2,)``, and an
            attention scaling of 1.0.
        """
        base = getattr(config, "rope_theta", None)
        if base is None:
            base = config.rope_parameters["rope_theta"]
        dim = int((getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads)
                  * getattr(config, "partial_rotary_factor", 1.0))
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
        return inv_freq, 1.0

    ROPE_INIT_FUNCTIONS.setdefault("default", default)


class _TextProcessor:
    """Text half of JinaEmbeddingsV4Processor.

    Its Qwen2.5-VL base does not construct under transformers 5; for text
    without images, ``process_texts`` is just the tokenizer call below (no
    image-token expansion).
    """

    text_max_length = 32768

    def __init__(self, path: str, **kwargs: Any) -> None:
        """Load the text tokenizer.

        Args:
            path: The model directory or Hub id.
            **kwargs: Options for ``AutoTokenizer.from_pretrained``
                (``use_fast`` is dropped).
        """
        from transformers import AutoTokenizer

        kwargs.pop("use_fast", None)
        self.tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)

    def process_texts(
        self, texts: Iterable[str], max_length: int | None = None, prefix: str | None = None,
        padding: bool | str | None = None,
    ) -> Any:
        """Tokenize texts into padded, truncated PyTorch tensors.

        Args:
            texts: The texts.
            max_length: The token limit, capped at :attr:`text_max_length`.
            prefix: If given, each text becomes ``"<prefix>: <text>"``.
            padding: The tokenizer padding mode (default ``longest``).

        Returns:
            The tokenizer's BatchEncoding (``input_ids``, ``attention_mask``, ...).
        """
        max_length = self.text_max_length if max_length is None else min(max_length, self.text_max_length)
        texts = [f"{prefix}: {text}" for text in texts] if prefix else list(texts)
        return self.tokenizer(texts, return_tensors="pt", padding=padding or "longest", max_length=max_length,
                              truncation=True)


def jina_v4_text_only(spec: ModelSpec) -> None:
    """Make jina-v4 load and tokenize as a text-only model under transformers 5.

    jina-v4's ``tokenize()`` fetches any text starting with "http" as an
    image URL and opens existing file paths as images. Chunks are text, so
    everything is tokenized as text, and the text tokenizer is exposed for
    the chunk planner. The patch also restores the default RoPE function,
    converts the LM's 4.x list-form ``_tied_weights_keys`` to the mapping
    transformers 5 expects, and replaces the processor with
    :class:`_TextProcessor`.

    Its forward() keeps its own bf16 autocast, so jina-v4 computes in bf16
    whatever --precision says.

    Args:
        spec: The jina-v4 model spec (its ``name`` and ``revision`` locate the code).
    """
    _default_rope()
    lm = _remote_class("qwen2_5_vl.Qwen2_5_VLForConditionalGeneration", spec.name, spec.revision)
    if isinstance(lm.__dict__.get("_tied_weights_keys"), list):  # 4.x list form; transformers 5 wants {target: source}
        lm._tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    processor = _remote_class("modeling_jina_embeddings_v4.JinaEmbeddingsV4Processor", spec.name, spec.revision)
    processor.from_pretrained = classmethod(lambda _cls, path, **kwargs: _TextProcessor(path, **kwargs))
    cls = _remote_class("custom_st.Transformer", spec.name, spec.revision)
    if getattr(cls, "_mintkit_text_only", False):
        return

    def tokenize(self: Any, texts: list[str], padding: bool | str = True) -> dict[str, Any]:
        """Tokenize every input as text.

        Args:
            texts: The input texts.
            padding: Unused; padding is always to the longest input.

        Returns:
            The tokenizer features renamed to ``text_<name>``, plus
            ``text_indices`` (the position of each text).
        """
        features = {f"text_{key}": value for key, value in
                    self.processor.process_texts(list(texts), max_length=self.max_seq_length).items()}
        features["text_indices"] = list(range(len(texts)))
        return features

    cls.tokenize = tokenize
    cls.tokenizer = property(lambda self: self.processor.tokenizer)
    cls._mintkit_text_only = True


def _reset_rotary(model: SentenceTransformer) -> None:
    """Recompute rotary ``inv_freq`` buffers that transformers 5 leaves uninitialised.

    Old remote rotary modules compute the non-persistent ``inv_freq`` buffer
    in ``__init__``. transformers 5 builds models on the meta device, so that
    buffer is left uninitialised (garbage or NaN) after loading. Recompute it
    with the module's own formula and drop any cos/sin cache built from it.
    jina-v3's LoRA dropout masks are also reset to ones.

    Checked: jina-v3's buffer came back off by up to 5e32 without this;
    outputs still looked plausible.

    Args:
        model: The loaded model; its modules are fixed in place.
    """
    for module in model.modules():
        if hasattr(module, "lora_dropout_mask"):  # jina-v3: initialised to ones (unused at dropout 0, reset anyway)
            module.lora_dropout_mask.fill_(1)
        if not hasattr(module, "inv_freq"):  # jina-v4's vision rotary is not reset: mintkit encodes text only
            continue
        if hasattr(module, "_compute_inv_freq"):  # jina-v3 (flash XLM-R rotary.py)
            module.inv_freq.copy_(module._compute_inv_freq(module.inv_freq.device).to(module.inv_freq.dtype))
            module._seq_len_cached, module._cos_cached, module._sin_cached = 0, None, None
            module._cos_k_cached = module._sin_k_cached = None
        elif hasattr(module, "rope_init_fn"):  # jina-v4 text rotary (Qwen2.5-VL, 4.x)
            inv_freq, scaling = module.rope_init_fn(module.config, module.inv_freq.device)
            module.inv_freq.copy_(inv_freq.to(module.inv_freq.dtype))
            if hasattr(module, "original_inv_freq"):
                module.original_inv_freq = module.inv_freq.clone()
            module.attention_scaling = scaling


AFTER_LOAD: dict[str, Callable[[SentenceTransformer], None]] = {"jina_v3_post_init": _reset_rotary, "jina_v4_text_only": _reset_rotary}

PATCHES: dict[str, Callable[[ModelSpec], None]] = {"jina_v3_post_init": jina_v3_post_init, "jina_v4_text_only": jina_v4_text_only}


def apply(spec: ModelSpec) -> None:
    """Apply a model's compatibility patches; call before loading it.

    Args:
        spec: The model spec; each name in its ``patches`` is looked up in :data:`PATCHES`.
    """
    for name in spec.patches:
        PATCHES[name](spec)


def after_load(spec: ModelSpec, model: SentenceTransformer) -> None:
    """Run a model's after-load fixes (under ``torch.no_grad``).

    Args:
        spec: The model spec; patches with an entry in :data:`AFTER_LOAD` run their fix.
        model: The freshly loaded model, fixed in place.
    """
    import torch

    with torch.no_grad():
        for name in spec.patches:
            if name in AFTER_LOAD:
                AFTER_LOAD[name](model)
