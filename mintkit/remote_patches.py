"""Minimal compatibility patches for pinned remote-code models under transformers 5.

Each patch is applied before loading, to the class transformers imports from the pinned remote-code commit,
and is recorded by name in ModelSpec.patches (and so in the run manifest).
"""


def _remote_class(reference, repo, revision):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    return get_class_from_dynamic_module(reference, repo, code_revision=revision)


def jina_v3_post_init(spec):
    """XLMRobertaLoRA.__init__ never calls post_init(), which transformers 5 needs (all_tied_weights_keys)."""
    cls = _remote_class("jinaai/xlm-roberta-flash-implementation--modeling_lora.XLMRobertaLoRA", spec.name,
                        spec.code_revision)
    if getattr(cls, "_mintkit_post_init", False):
        return
    original = cls.__init__

    def __init__(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if not hasattr(self, "all_tied_weights_keys"):
            self.post_init()

    cls.__init__ = __init__
    cls._mintkit_post_init = True


def _default_rope():
    """transformers 5 dropped ROPE_INIT_FUNCTIONS["default"], which jina-v4's bundled qwen2_5_vl.py (4.x) looks up.
    Restore it with the original RoPE formula (as transformers 5's compute_default_rope_parameters)."""
    import torch
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    def default(config, device=None, seq_len=None, **kwargs):
        base = getattr(config, "rope_theta", None)
        if base is None:
            base = config.rope_parameters["rope_theta"]
        dim = int((getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads)
                  * getattr(config, "partial_rotary_factor", 1.0))
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim))
        return inv_freq, 1.0

    ROPE_INIT_FUNCTIONS.setdefault("default", default)


class _TextProcessor:
    """Text half of JinaEmbeddingsV4Processor. Its Qwen2.5-VL base does not construct under transformers 5;
    for text without images, process_texts is just the tokenizer call below (no image-token expansion)."""

    text_max_length = 32768

    def __init__(self, path, **kwargs):
        from transformers import AutoTokenizer

        kwargs.pop("use_fast", None)
        self.tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)

    def process_texts(self, texts, max_length=None, prefix=None, padding=None):
        max_length = self.text_max_length if max_length is None else min(max_length, self.text_max_length)
        texts = [f"{prefix}: {text}" for text in texts] if prefix else list(texts)
        return self.tokenizer(texts, return_tensors="pt", padding=padding or "longest", max_length=max_length,
                              truncation=True)


def jina_v4_text_only(spec):
    """jina-v4's tokenize() fetches any text starting with "http" as an image URL and opens existing file paths
    as images. Chunks are text: tokenize everything as text, and expose the text tokenizer for the chunk planner.
    Its forward() keeps its own bf16 autocast, so jina-v4 computes in bf16 whatever --precision says."""
    _default_rope()
    lm = _remote_class("qwen2_5_vl.Qwen2_5_VLForConditionalGeneration", spec.name, spec.revision)
    if isinstance(lm.__dict__.get("_tied_weights_keys"), list):  # 4.x list form; transformers 5 wants {target: source}
        lm._tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    processor = _remote_class("modeling_jina_embeddings_v4.JinaEmbeddingsV4Processor", spec.name, spec.revision)
    processor.from_pretrained = classmethod(lambda _cls, path, **kwargs: _TextProcessor(path, **kwargs))
    cls = _remote_class("custom_st.Transformer", spec.name, spec.revision)
    if getattr(cls, "_mintkit_text_only", False):
        return

    def tokenize(self, texts, padding=True):
        features = {f"text_{key}": value for key, value in
                    self.processor.process_texts(list(texts), max_length=self.max_seq_length).items()}
        features["text_indices"] = list(range(len(texts)))
        return features

    cls.tokenize = tokenize
    cls.tokenizer = property(lambda self: self.processor.tokenizer)
    cls._mintkit_text_only = True


def _reset_rotary(model):
    """Old remote rotary modules compute the non-persistent inv_freq buffer in __init__. transformers 5 builds
    models on the meta device, so that buffer is left uninitialised (garbage or NaN) after loading. Recompute it
    with the module's own formula and drop any cos/sin cache built from it.
    Checked: jina-v3's buffer came back off by up to 5e32 without this; outputs still looked plausible."""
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


AFTER_LOAD = {"jina_v3_post_init": _reset_rotary, "jina_v4_text_only": _reset_rotary}

PATCHES = {"jina_v3_post_init": jina_v3_post_init, "jina_v4_text_only": jina_v4_text_only}


def apply(spec):
    for name in spec.patches:
        PATCHES[name](spec)


def after_load(spec, model):
    import torch

    with torch.no_grad():
        for name in spec.patches:
            if name in AFTER_LOAD:
                AFTER_LOAD[name](model)
