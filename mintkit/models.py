"""Known embedding recipes and their card eligibility."""

from dataclasses import dataclass
from pathlib import Path



@dataclass(frozen=True)
class ModelSpec:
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

    def load(self, device: str, *, query: bool = False, revision: str | None = None, precision: str = "fp32"):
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
        if self.patches:
            from .remote_patches import apply

            apply(self)
        model = SentenceTransformer(self.name, device=device, revision=revision or self.revision,
                                    model_kwargs=model_kwargs, **kwargs)
        if self.patches:
            from .remote_patches import after_load

            after_load(self, model)
        model.to(PRECISIONS[precision](torch))
        return model


PRECISIONS = {"fp32": lambda torch: torch.float32, "fp16": lambda torch: torch.float16, "bf16": lambda torch: torch.bfloat16}


def resolve_precision(requested: str, device: str, spec: ModelSpec) -> str:
    """Pick the encoder precision: fp16 only on accelerators and for models checked against fp32."""
    if requested == "auto":
        return "fp16" if device.startswith("cuda") and spec.half_safe else "fp32"
    if requested == "fp16" and device == "cpu":
        raise ValueError("--precision fp16 requires a cuda or mps device")
    return requested


def default_device() -> str:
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
