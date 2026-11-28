"""Known embedding recipes and their card eligibility."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


@dataclass(frozen=True)
class ModelSpec:
    """A registered embedding model: identity, dimensions, prefixes, context length and loading options.

    Attributes:
        alias: The short name used on the command line and in output paths (``bge``).
        name: The Hugging Face model id, or a local snapshot directory.
        dim: The native embedding width.
        profile: The ClawMARc embedding profile id; 0 means the model has no
            registered card format, so only full-width vectors are written.
        query_prefix: Text prepended to queries at evaluation time.
        mrl: Whether the model was trained with Matryoshka representation
            learning (truncated vectors stay meaningful).
    """
    alias: str
    name: str
    dim: int
    profile: int = 0
    query_prefix: str = ""
    mrl: bool = False
    task_adapter: bool = False  # jina-v3: LoRA adapter chosen at load time (retrieval.passage / retrieval.query)
    half_safe: bool = False  # fp16 document vectors checked against fp32 (cosine >= 0.9995)
    doc_prefix: str = ""  # prepended to every document chunk (e5: "passage: "); part of the model's input contract
    remote_code: bool = False  # needs trust_remote_code; refused without --allow-remote-code
    revision: str | None = None  # pinned model commit, used unless --model-revision overrides it
    default_task: str | None = None  # remote-code task adapter for documents (queries: query_task)
    query_task: str | None = None
    code_revision: str | None = None  # pinned commit of a separate remote-code repository (jina-v3)
    input_prefix: str = ""  # feature-name prefix the model's first module expects (jina-v4: "text_")
    patches: tuple[str, ...] = ()  # compatibility patches from mintkit.remote_patches, applied before loading
    max_tokens: int = 512  # native context length
    params_m: int = 0  # parameters, millions
    pooling: str = "mean"
    direct_ids: bool = True  # planned token ids can be fed to the model's modules directly

    def load(
        self, device: str, *, query: bool = False, revision: str | None = None, precision: str = "fp32",
    ) -> SentenceTransformer:
        """Load the model with sentence-transformers.

        Remote-code models get ``trust_remote_code`` (with the pinned code
        revision) and their task adapter. Compatibility patches listed in
        :attr:`patches` are applied before loading and their after-load fixes
        afterwards. The weights are cast to ``precision`` explicitly.

        Args:
            device: The torch device to load onto (``cpu``, ``cuda:0``, ``mps``, ...).
            query: Select the query task adapter instead of the document one.
            revision: A model commit overriding the pinned :attr:`revision`.
            precision: ``fp32``, ``fp16`` or ``bf16``.

        Returns:
            The loaded SentenceTransformer, in eval mode on ``device``.
        """
        import torch
        from sentence_transformers import SentenceTransformer

        # The dtype is always explicit: transformers 5 otherwise loads a checkpoint in its stored dtype (Qwen3: bf16).
        model_kwargs = {"dtype": PRECISIONS[precision](torch)}
        kwargs = {}
        if self.task_adapter or self.remote_code:
            kwargs["trust_remote_code"] = True
            if self.code_revision:  # pins the config class; sentence-transformers keeps model_kwargs' code_revision
                kwargs["config_kwargs"] = {"code_revision": self.code_revision}  # for the main repo's custom_st.py
            task = self.query_task if query else self.default_task
            if task:
                model_kwargs["default_task"] = task
        # Patches import the remote classes by revision, so they must see the --model-revision override too.
        effective = replace(self, revision=revision or self.revision)
        if self.patches:
            from .remote_patches import apply

            apply(effective)
        model = SentenceTransformer(self.name, device=device, revision=effective.revision,
                                    model_kwargs=model_kwargs, **kwargs)
        if self.patches:
            from .remote_patches import after_load

            after_load(effective, model)
        model.to(PRECISIONS[precision](torch))
        return model


# Precision name -> function from the torch module to the matching dtype (torch is imported lazily).
PRECISIONS: dict[str, Callable[[Any], Any]] = {
    "fp32": lambda torch: torch.float32, "fp16": lambda torch: torch.float16, "bf16": lambda torch: torch.bfloat16,
}


def resolve_precision(requested: str, device: str, spec: ModelSpec) -> str:
    """Choose the encoder precision for one model.

    Args:
        requested: The ``--precision`` value: ``auto``, ``fp32``, ``fp16`` or ``bf16``.
        device: The embedding device.
        spec: The model; ``auto`` picks fp16 only on CUDA and only for models
            marked :attr:`ModelSpec.half_safe`.

    Returns:
        The concrete precision name.

    Raises:
        ValueError: If fp16 is requested on the CPU.
    """
    if requested == "auto":
        return "fp16" if device.startswith("cuda") and spec.half_safe else "fp32"
    if requested == "fp16" and device == "cpu":
        raise ValueError("--precision fp16 requires a cuda or mps device")
    return requested


def default_device() -> str:
    """Pick the best available torch device.

    Returns:
        ``cuda`` if available, else ``mps``, else ``cpu`` (also when torch is
        not installed).
    """
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


QWEN3_QUERY = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"

MODELS = {
    "bge": ModelSpec("bge", "BAAI/bge-small-en-v1.5", 384, 1, "Represent this sentence for searching relevant passages: ",
                     half_safe=True, params_m=33, pooling="cls"),
    "mbert": ModelSpec("mbert", "bert-base-multilingual-cased", 768, 2, params_m=178),
    "mpnet": ModelSpec("mpnet", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2", 768, 3, half_safe=True,
                       params_m=278),
    "e5": ModelSpec("e5", "intfloat/multilingual-e5-base", 768, query_prefix="query: ", doc_prefix="passage: ",
                    params_m=278),
    "bge-m3": ModelSpec("bge-m3", "BAAI/bge-m3", 1024, mrl=False, max_tokens=8192, params_m=568, pooling="cls"),
    "qwen3": ModelSpec("qwen3", "Qwen/Qwen3-Embedding-0.6B", 1024, query_prefix=QWEN3_QUERY, mrl=True,
                       max_tokens=32768, params_m=596, pooling="lasttoken"),
    "jina-v3": ModelSpec("jina-v3", "jinaai/jina-embeddings-v3", 1024, mrl=True, task_adapter=True, remote_code=True,
                         default_task="retrieval.passage", query_task="retrieval.query", max_tokens=8192,
                         params_m=572, revision="ab036b023d30b4d1138c4c3bfa9f0c445ab455d6",
                         code_revision="bd55a5ec8e6c0fb1d6c26efb4b6a4a74ce8a88d3", patches=("jina_v3_post_init",)),
    "jina-v4": ModelSpec("jina-v4", "jinaai/jina-embeddings-v4", 2048, query_prefix="Query: ", doc_prefix="Passage: ",
                         mrl=True, remote_code=True, default_task="retrieval", query_task="retrieval",
                         max_tokens=32768, params_m=3750, revision="853c867b65b749f3c3c72a06868140d842e04f06",
                         input_prefix="text_", patches=("jina_v4_text_only",)),
}


def resolve_models(names: list[str], *, allow_remote_code: bool, revision: str | None) -> dict[str, ModelSpec]:
    """Resolve ``--models`` entries to registered model specs.

    Each name may be an alias from :data:`MODELS`, a registered Hugging Face
    model id, or a local snapshot directory whose name matches a registered
    model (the spec is then copied with ``name`` set to the resolved directory).

    Remote-code models are only allowed with ``allow_remote_code`` and when
    the code is pinned: by the spec's own revision, by a full 40-hex-digit
    ``revision``, or by loading from a local directory.

    Args:
        names: The requested models.
        allow_remote_code: Whether ``--allow-remote-code`` was given.
        revision: The ``--model-revision`` override, if any.

    Returns:
        ``{alias: spec}`` in request order.

    Raises:
        ValueError: For an unknown model, refused remote code or a model
            requested twice.
    """
    selected = {}
    for name in names:
        if name in MODELS:
            spec = MODELS[name]
        else:
            candidates = [model for model in MODELS.values() if model.name == name or (
                Path(name).expanduser().is_dir() and Path(name).name == Path(model.name).name
            )]
            if not candidates:
                raise ValueError(f"Unknown model {name!r}")
            original = candidates[0]
            from dataclasses import replace
            spec = replace(original, name=str(Path(name).expanduser().resolve()) if Path(name).expanduser().is_dir() else name)
        pinned = revision is not None and len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)
        pinned = pinned or (revision is None and spec.revision is not None)
        if (spec.task_adapter or spec.remote_code) and (not allow_remote_code or not (pinned or Path(spec.name).is_dir())):
            raise ValueError(f"{spec.alias} runs remote code: pass --allow-remote-code (the model commit is pinned)")
        if spec.alias in selected:
            raise ValueError(f"Duplicate model: {spec.alias}")
        selected[spec.alias] = spec
    return selected
