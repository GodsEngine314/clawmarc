"""Prepare, batch-embed, and sign source documents."""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import traceback
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, Future
from copy import deepcopy
from collections import OrderedDict, defaultdict
from threading import Lock, local
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar

import numpy as np

from . import _ref
from .chunking import Chunker, PlannedChunks, model_body_limit, plan_with_chunker
from .reductions import normalize

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

    from .models import ModelSpec
    from .reductions import Reduction
    from .sources.base import Doc
    from .timing import Timing

T = TypeVar("T")

# Type aliases used across the producer and the pipeline.
ChunkInputs = list[list[int]]  # encoder token ids of each chunk of one document
Plan: TypeAlias = _ref.ChunkPlan  # a reference ChunkPlan or its PlannedChunks subclass
Planned = dict[str, dict[int, Future]]  # {group label: {window index: Future[(Plan, ChunkInputs)]}}
WindowVectors = dict[int, dict[str, tuple[Plan, np.ndarray]]]  # {window index: {group label: (plan, chunk vectors)}}

# title_source for a dataset title kept on the card but left out of the
# embedded text (Doc.embed_title=False). Titles from these sources are never
# embedded, matching the reference's rule for synthetic and filename titles.
UNEMBEDDED_DATASET_TITLE = "dataset-unembedded"
UNEMBEDDED_TITLE_SOURCES = {"synthetic", "filename", UNEMBEDDED_DATASET_TITLE}


def failure(doc_id: str, model: str, stage: str, exc: BaseException) -> dict[str, str]:
    """Build the record written to ``failures.jsonl`` for a document that failed.

    Args:
        doc_id: The document id.
        model: The model alias (``no-embed`` for runs without a model).
        stage: Where it failed: ``extract``, ``prepare``, ``embed`` or ``pack_sign``.
        exc: The exception.

    Returns:
        ``doc_id``, ``model``, ``stage``, ``error`` (the message) and the
        formatted ``traceback``.
    """
    return {
        "doc_id": doc_id, "model": model, "stage": stage, "error": str(exc),
        "traceback": "".join(traceback.format_exception(exc)),
    }


def prepared_template(prep: _ref.Prepared, *, include_preimage: bool = False) -> dict[str, Any]:
    """Serialise a Prepared document for the journal, without its large text fields.

    The template holds everything needed to pack and sign the card again
    (in a signing process, or later by ``mintkit reduce``) but not the
    extracted and full text. Byte fields are hex-encoded and the text
    segments become a dict.

    Args:
        prep: The prepared document.
        include_preimage: Keep the embedding preimage text (needed when the
            card will include it, or for signing in another process);
            otherwise it is replaced by an empty string.

    Returns:
        A JSON-serialisable dict of the Prepared fields plus
        ``preimage_sha256``, the SHA-256 of the preimage, which is always kept.
    """
    fields = {
        field.name: getattr(prep, field.name)
        for field in dataclasses.fields(prep)
        if field.name not in {"extracted_text", "full_text", "preimage", "segments"}
    }
    for key in ("object_sha256", "machine_payload", "source_or_manifest_sha256"):
        fields[key] = fields[key].hex()
    fields["segments"] = dataclasses.asdict(prep.segments)
    fields["preimage"] = prep.preimage if include_preimage else ""
    fields["preimage_sha256"] = hashlib.sha256(prep.preimage.encode()).hexdigest()
    return fields


def restore_template(fields: dict[str, Any]) -> _ref.Prepared:
    """Rebuild a Prepared document from a journal template.

    Args:
        fields: A template from :func:`prepared_template`; it is not modified.

    Returns:
        The Prepared, with ``extracted_text`` and ``full_text`` empty and the
        preimage as stored in the template.
    """
    fields = fields.copy()
    fields.pop("preimage_sha256")
    for key in ("object_sha256", "machine_payload", "source_or_manifest_sha256"):
        fields[key] = bytes.fromhex(fields[key])
    fields["segments"] = _ref.TextSegments(**fields["segments"])
    return _ref.Prepared(**fields, extracted_text="", full_text="")


def _span_metadata(plan: Plan) -> list[dict[str, Any]]:
    """Describe each planned chunk for the chunk cache.

    Args:
        plan: The document's chunk plan.

    Returns:
        One dict per chunk with its ``kind``, ``section_path``, ``char_span``
        (or None), ``token_start`` and ``token_end``.
    """
    return [{
        "kind": chunk.kind, "section_path": chunk.section_path, "char_span": chunk.char_span,
        "token_start": chunk.token_start, "token_end": chunk.token_end,
    } for chunk in plan.chunks]


class _RecordingTokenizer:
    """Forward to a tokenizer and keep the ids of the last whole-text call; plan_chunks tokenizes once.

    The planner tokenizes the whole preimage once and cuts chunks out of the
    resulting ids, so after planning :attr:`ids` holds the document's token
    ids and each chunk's encoder input is ``ids[token_start:token_end]``.

    With skip_decode, chunk texts come back empty: the encoder reads the ids, and only ctxprefix needs text.
    """

    def __init__(self, tokenizer: Any, skip_decode: bool = False) -> None:
        """Wrap a tokenizer.

        The wrapper's own attributes are set with ``object.__setattr__``,
        bypassing the forwarding ``__setattr__``.

        Args:
            tokenizer: A Hugging Face tokenizer.
            skip_decode: Make :meth:`decode` return empty strings.
        """
        object.__setattr__(self, "_tokenizer", tokenizer)
        object.__setattr__(self, "ids", None)
        object.__setattr__(self, "skip_decode", skip_decode)

    def decode(self, *args: Any, **kwargs: Any) -> str:
        """Decode token ids with the wrapped tokenizer, or return ``""`` when skip_decode is set."""
        return "" if self.skip_decode else self._tokenizer.decode(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        """Forward attribute reads to the wrapped tokenizer."""
        return getattr(self._tokenizer, name)

    def __setattr__(self, name: str, value: Any) -> None:
        """Forward attribute writes (such as model_max_length) to the wrapped tokenizer."""
        setattr(self._tokenizer, name, value)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Tokenize with the wrapped tokenizer and remember the ``input_ids``.

        Returns:
            The wrapped tokenizer's BatchEncoding.
        """
        encoded = self._tokenizer(*args, **kwargs)
        object.__setattr__(self, "ids", list(encoded["input_ids"]))
        return encoded

    def encode(self, *args: Any, **kwargs: Any) -> list[int]:
        """Encode with the wrapped tokenizer and remember the ids.

        Returns:
            The token ids.
        """
        ids = self._tokenizer.encode(*args, **kwargs)
        object.__setattr__(self, "ids", list(ids))
        return ids


def _prefix_ids(tokenizer: Any, doc_prefix: str) -> list[int]:
    """Tokenize a document prefix so that it joins planned body ids as the text would.

    Body ids are tokenized without a leading space. When the tokenizer marks
    word starts itself (SentencePiece ``▁``), ``tokenize(prefix + "x")`` ends
    with ``tokenize("x")`` and the ids before it are the prefix (e5's
    ``"passage: "`` gives ``passage:`` with no stray space token). Otherwise
    (byte-level BPE without ``add_prefix_space``, such as jina-v4's
    ``"Passage: "``) the trailing space is kept as its own token, so the model
    reads ``Passage: The`` rather than ``Passage:The``.

    Args:
        tokenizer: The model's tokenizer.
        doc_prefix: The document prefix, e.g. ``"passage: "``.

    Returns:
        The prefix token ids, without special tokens.
    """
    probe = tokenizer("x", add_special_tokens=False)["input_ids"]
    joined = tokenizer(doc_prefix + "x", add_special_tokens=False)["input_ids"]
    if probe and len(joined) > len(probe) and joined[-len(probe):] == probe:
        return list(joined[:-len(probe)])
    return list(tokenizer(doc_prefix, add_special_tokens=False)["input_ids"])


class DirectEncoder:
    """Run planned token ids through the model's own modules (transformer, pooling, normalize).

    This skips decoding chunks to text and re-tokenizing them in
    ``SentenceTransformer.encode``, which is both faster and exact: the
    encoder sees precisely the planned tokens.
    """

    def __init__(
        self, model: SentenceTransformer, device: str, doc_prefix: str = "", input_prefix: str = "",
    ) -> None:
        """Work out how to frame chunk ids for this model.

        The tokenizer's special-token template is found by tokenizing ``"x"``
        with and without special tokens: what comes before the inner ids is
        the prefix (such as ``[CLS]``), what comes after is the suffix.

        Args:
            model: The loaded SentenceTransformer.
            device: The device to send input tensors to.
            doc_prefix: Model-required document text (e5's ``"passage: "``),
                tokenized and added after the special prefix.
            input_prefix: A prefix for feature names (jina-v4 expects ``text_input_ids``, ...).

        Raises:
            ValueError: If the special-token template cannot be located.
        """
        import torch

        tokenizer = model.tokenizer
        inner = tokenizer("x", add_special_tokens=False)["input_ids"]
        full = tokenizer("x")["input_ids"]
        start = next((i for i in range(len(full) - len(inner) + 1) if full[i:i + len(inner)] == inner), None)
        if not inner or start is None:
            raise ValueError("Cannot locate the special-token template of the tokenizer")
        self.prefix, self.suffix = list(full[:start]), list(full[start + len(inner):])
        if doc_prefix:  # e5 "passage: ": the model's input contract, outside the chunk's body-token budget
            self.prefix += _prefix_ids(tokenizer, doc_prefix)
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.token_types = "token_type_ids" in getattr(tokenizer, "model_input_names", ())
        self.limit = (model.max_seq_length or tokenizer.model_max_length) - len(self.prefix) - len(self.suffix)
        self.model, self.device, self.torch = model, device, torch
        self.input_prefix = input_prefix
        self.pin = device.startswith("cuda")

    def __call__(self, id_lists: Sequence[Sequence[int]], batch_size: int) -> np.ndarray:
        """Embed chunks given as token ids.

        Each chunk becomes ``prefix + ids[:limit] + suffix``; a batch is
        right-padded with the pad token and masked accordingly.

        Args:
            id_lists: The body token ids of each chunk.
            batch_size: The number of chunks per forward pass.

        Returns:
            L2-normalised float32 embeddings, shape ``(len(id_lists), dim)``,
            in input order.
        """
        torch = self.torch
        parts = []
        for begin in range(0, len(id_lists), batch_size):
            rows = [self.prefix + list(ids[:self.limit]) + self.suffix for ids in id_lists[begin:begin + batch_size]]
            width = max(map(len, rows))
            input_ids = np.full((len(rows), width), self.pad, dtype=np.int64)
            mask = np.zeros((len(rows), width), dtype=np.int64)
            for row, ids in enumerate(rows):
                input_ids[row, :len(ids)] = ids
                mask[row, :len(ids)] = 1
            features = {"input_ids": input_ids, "attention_mask": mask}
            if self.token_types:
                features["token_type_ids"] = np.zeros_like(input_ids)
            tensors = {}
            for key, value in features.items():
                tensor = torch.from_numpy(value)
                if self.pin:
                    tensor = tensor.pin_memory()
                tensors[self.input_prefix + key] = tensor.to(self.device, non_blocking=self.pin)
            if self.input_prefix:
                tensors[self.input_prefix + "indices"] = list(range(len(rows)))
            with torch.inference_mode():
                pooled = self.model(tensors)["sentence_embedding"]
                parts.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy())
        return np.concatenate(parts)


def _settled(function: Callable[..., T], *args: Any) -> Future[T]:
    """Run a function now and wrap the outcome in a completed Future.

    It stands in for ``executor.submit`` when there is no executor, so
    callers can treat both cases alike.

    Args:
        function: The function to call.
        *args: Its arguments.

    Returns:
        A Future holding the result, or the exception if it raised.
    """
    future = Future()
    try:
        future.set_result(function(*args))
    except Exception as exc:
        future.set_exception(exc)
    return future


class TextCache:
    """Share prepared documents between model passes under a byte limit.

    A run with several models reads and extracts each document once per
    model; the cache keeps recently prepared documents so later passes can
    reuse them. Entries are evicted least recently used first. Thread-safe.
    """

    def __init__(self, limit_mb: int) -> None:
        """Create an empty cache.

        Args:
            limit_mb: The size limit in megabytes; 0 disables caching.
        """
        self.limit = limit_mb * 1024**2
        self.size = 0
        self.entries = OrderedDict()
        self.lock = Lock()

    def get(self, doc: Doc, prepare: Callable[[Doc], _ref.Prepared]) -> _ref.Prepared:
        """Return the prepared document, preparing it on a cache miss.

        Text documents are keyed by id, text hash, title and ``embed_title``;
        file documents by id, path, size, mtime and ctime, so a changed file
        is prepared again. The size of an entry is estimated from its payload
        and text fields; an entry larger than the whole limit is not cached.

        Args:
            doc: The source document.
            prepare: The function that prepares it on a miss.

        Returns:
            The Prepared document.
        """
        if not self.limit:
            return prepare(doc)
        if doc.path is None:
            key = doc.doc_id, hashlib.sha256(doc.text.encode()).digest(), doc.title, doc.embed_title
        else:
            stat = doc.path.stat()
            key = doc.doc_id, doc.path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key][0]
        value = prepare(doc)
        cost = 2048 + len(value.machine_payload) + 4 * sum(map(len, (
            value.extracted_text, value.full_text, value.body_text, value.preimage, value.segments.abstract,
        )))
        if cost > self.limit:
            return value
        with self.lock:
            if key in self.entries:
                self.size -= self.entries.pop(key)[1]
            self.entries[key] = value, cost
            self.size += cost
            while self.size > self.limit:
                self.size -= self.entries.popitem(last=False)[1][1]
        return value


class Producer:
    """Prepare, plan, embed, reduce, pack and sign documents for one model and its chunker/reduction variants.

    A *variant* is one output: a (chunker, reduction) pair. Variants whose
    chunk inputs are the same (same chunker, and not ctxprefix, which
    changes the inputs) form a *group*: its chunks are planned and embedded
    once and every reduction in the group is applied to the same chunk vectors.

    Attributes:
        variants: ``(chunker or None, reduction, cache key, output key)`` for
            every output. The cache key names the group and its chunk cache;
            the output key is the output's path under ``cards/<alias>/``.
        groups: ``{cache key: (chunker or None, [reductions])}``.
        model: The loaded SentenceTransformer, or None until :meth:`_load`.
        direct: The :class:`DirectEncoder`, or None when chunk text is re-tokenized.
        default_limit: The model's default body token limit, set on load.
    """

    def __init__(
        self, args: argparse.Namespace, source_name: str, spec: ModelSpec | None,
        reductions: list[Reduction], timing: Timing | None, text_cache: TextCache | None = None, *,
        chunkers: Sequence[Chunker] | None = None, default_limit: int | None = None,
    ) -> None:
        """Store the run settings, content policy and signing context, and build the variant groups.

        The model itself is loaded lazily (see :meth:`_load`).

        Args:
            args: The mint settings (device, batching, card options and the
                reference's run options such as the signing key).
            source_name: The source's name; artifact paths become
                ``<source_name>/<doc_id>``.
            spec: The model, or None for a no-embed run.
            reductions: The reductions to produce.
            timing: Where stage times are recorded (None in signing workers,
                which never time anything themselves).
            text_cache: A cache shared with other model passes, if any.
            chunkers: The ``--chunkers``, or None for the reference fixed chunker only.
            default_limit: The model's default body token limit, if already
                known (worker processes get it from the parent so variant
                paths match before any model is loaded).
        """
        self.args = args
        self.source_name = source_name
        self.spec = spec
        self.timing = timing
        self.text_cache = text_cache
        self.model = None
        self.direct = None
        self.precision = getattr(args, "precisions", None) or {}
        self.precision = self.precision.get(spec.alias, "fp32") if spec is not None else None
        self.tokenizers = local()
        self.tokenizer_lock = Lock()
        self.reductions = reductions
        self.chunkers = list(chunkers) if chunkers else None
        self.default_limit = default_limit
        self._rebuild_groups()
        self.policy = _ref.resolve_content_policy(args)
        self.signing = _ref.signing_context(args)

    def _chunker_prefix(self, chunker: Chunker | None) -> str | None:
        """Output prefix for a chunker: None for the default chunker (legacy paths), else its label."""
        if chunker is None:
            return None
        if self.default_limit is not None and chunker.is_default_for(self.default_limit):
            return None
        return chunker.label

    def _rebuild_groups(self) -> None:
        """Recompute :attr:`variants` and :attr:`groups` from the chunkers and reductions.

        Called again once the model is loaded, since only then is it known
        which chunker is the model's default (and so keeps legacy paths).
        """
        active_chunkers = self.chunkers if self.chunkers is not None else [None]
        self.variants = []
        self.groups = {}
        for chunker in active_chunkers:
            prefix = self._chunker_prefix(chunker)
            for reduction in self.reductions:
                cache_key = reduction.chunking_label_for(prefix)
                output_key = f"{prefix}/{reduction.label}" if prefix else reduction.label
                self.variants.append((chunker, reduction, cache_key, output_key))
                if cache_key not in self.groups:
                    self.groups[cache_key] = (chunker, [reduction])
                else:
                    self.groups[cache_key][1].append(reduction)

    def prepare(self, doc: Doc) -> _ref.Prepared:
        """Prepare a document, through the shared text cache if there is one.

        Args:
            doc: The source document.

        Returns:
            The Prepared document (see :meth:`_prepare_document`).
        """
        return self.text_cache.get(doc, self._prepare_document) if self.text_cache else self._prepare_document(doc)

    def _prepare_document(self, doc: Doc) -> _ref.Prepared:
        """Extract and prepare a document with the reference ``prepare_card``.

        File documents are read and extracted with strict tool checks; text
        documents are prepared as ``text/plain`` with their dataset title
        (or a synthetic ``"<source> <doc_id>"`` title). When a dataset title
        must not be embedded, the preimage is rebuilt without it and the
        title source is recorded as ``dataset-unembedded``.

        Args:
            doc: The source document.

        Returns:
            The Prepared document: card fields, extracted text, the embedding
            preimage and whether it wants a vector.

        Raises:
            _ref.ExtractionError: If text extraction fails.
        """
        name = f"{self.source_name}/{doc.doc_id}"
        if doc.path is not None:
            prep = _ref.prepare_card(
                doc.path.read_bytes(), doc.path.name, self.args, path=doc.path,
                content_policy=self.policy, strict_tools=True,
            )
            prep.artifact_path = name
            return prep
        prep = _ref.prepare_card(
            doc.text.encode("utf-8"), name, self.args, mime="text/plain", content_policy=self.policy,
            dataset_title=doc.title, synthetic_title=f"{self.source_name} {doc.doc_id}",
        )
        if not doc.embed_title and prep.title_source == "dataset":
            # The sidecar's title_source records that the card title was not embedded.
            prep = dataclasses.replace(
                prep, title_source=UNEMBEDDED_DATASET_TITLE,
                preimage=_ref.embedding_source_text(prep.segments, prep.full_text, include_title=False),
            )
        return prep

    def _load(self) -> None:
        """Load the model, set the default body limit and warm the model up.

        Also applies ``--torch-threads`` on the CPU, rebuilds the variant
        groups now that the default limit is known, creates the
        :class:`DirectEncoder` when ``--direct-ids`` is on and the model
        supports it, and encodes one warm-up string.

        Raises:
            ValueError: If ``--direct-ids`` is requested for a model that is not a torch Module.
        """
        with self.timing.measure("load"):
            if self.args.device == "cpu" and self.args.torch_threads is not None:
                try:
                    import torch
                except ImportError:
                    pass
                else:
                    torch.set_num_threads(self.args.torch_threads)
            self.model = self.spec.load(self.args.device, revision=self.args.model_revision, precision=self.precision)
            self.default_limit = _ref.body_tokens_for(self.model)
            self._rebuild_groups()
            if getattr(self.args, "direct_ids", False):
                from torch.nn import Module

                if not isinstance(self.model, Module):
                    raise ValueError(f"{self.spec.alias} does not support --direct-ids; pass --no-direct-ids")
                if self.spec.direct_ids:
                    self.direct = DirectEncoder(self.model, self.args.device, self.spec.doc_prefix, self.spec.input_prefix)
        with self.timing.measure("warmup", accelerator=True):
            self.model.encode(["mintkit warm-up"], normalize_embeddings=True, show_progress_bar=False)

    def uses_direct_ids(self) -> bool:
        """Tell whether this run feeds planned token ids to the encoder.

        Decided from the settings and the model spec rather than from
        ``self.direct``, so producers that never load the model (signing and
        planning worker processes, ``mintkit reduce``) agree with the parent.

        Returns:
            True if ``--direct-ids`` is on and the model supports it.
        """
        return bool(getattr(self.args, "direct_ids", False)) and self.spec is not None and self.spec.direct_ids

    def _plan(
        self, prep: _ref.Prepared, reduction: Reduction, chunker: Chunker | None = None,
    ) -> tuple[Plan, ChunkInputs]:
        """Plan one document's chunks, timed as the ``chunk`` stage.

        Each thread uses its own deep copy of the tokenizer (fast tokenizers
        are not safe to share between threads); if the tokenizer cannot be
        copied, the shared one is used under a lock.

        Args:
            prep: The prepared document.
            reduction: A reduction of the group (only ctxprefix changes planning).
            chunker: The group's chunker, or None for the reference default.

        Returns:
            The plan and the encoder token ids of each chunk (see
            :meth:`_plan_with_tokenizer`).
        """
        with self.timing.measure("chunk"):
            if not hasattr(self.tokenizers, "value"):
                try:
                    self.tokenizers.value = deepcopy(self.model.tokenizer)
                except (TypeError, AttributeError, RuntimeError):
                    self.tokenizers.value = None
            if self.tokenizers.value is not None:
                return self._plan_with_tokenizer(prep, reduction, self.tokenizers.value, chunker)
            with self.tokenizer_lock:
                return self._plan_with_tokenizer(prep, reduction, self.model.tokenizer, chunker)

    def _plan_with_tokenizer(
        self, prep: _ref.Prepared, reduction: Reduction, tokenizer: Any, chunker: Chunker | None = None,
    ) -> tuple[Plan, ChunkInputs]:
        """Plan one document's chunks with a given tokenizer.

        There are three cases:

        * Default chunker (none, or ``fixed:<model limit>``): the reference
          ``plan_chunks`` with ``fixed:<limit>``.
        * Any other chunker: :func:`chunking.plan_with_chunker`, limited to
          what the model can take.
        * ctxprefix: fixed windows over the body, each prefixed with the
          title tokens (if ``title=1``) and up to ``prev_tokens`` tokens of
          the previous window. The previous-window prefix takes at most half
          the window and the title at most half of the rest. Only plain fixed
          chunkers are allowed.

        In the first two cases the encoder inputs are slices of the single
        tokenisation recorded by :class:`_RecordingTokenizer`.

        Args:
            prep: The prepared document.
            reduction: A reduction of the group.
            tokenizer: The tokenizer to use.
            chunker: The group's chunker, or None for the reference default.

        Returns:
            The plan, and for each chunk the token ids to feed the encoder.

        Raises:
            ValueError: If the token ids do not match the planned spans, if
                ctxprefix is used with a non-plain chunker, or if the chunker
                needs more tokens than the model accepts.
        """
        default_limit = _ref.body_tokens_for(self.model)
        if reduction.name != "ctxprefix":
            max_limit = model_body_limit(self.model, self.spec) if chunker is not None else None
            recorder = _RecordingTokenizer(tokenizer, skip_decode=self.direct is not None)
            if chunker is None or chunker.is_default_for(default_limit):
                plan = _ref.plan_chunks(prep, recorder, f"fixed:{default_limit}")
            else:
                plan = plan_with_chunker(prep, recorder, chunker, model_limit=max_limit)
            ids = [recorder.ids[chunk.token_start:chunk.token_end] for chunk in plan.chunks]
            if any(len(chunk_ids) != count for chunk_ids, count in zip(ids, plan.token_counts, strict=True)):
                raise ValueError("Planned token ids do not match the chunk spans")
            return plan, ids
        if chunker is not None and not chunker.is_plain_fixed:
            raise ValueError(f"ctxprefix is only supported with plain fixed chunkers, not {chunker.spec!r}")
        limit = chunker.max_tokens if chunker is not None else default_limit
        if chunker is not None:
            max_limit = model_body_limit(self.model, self.spec)
            if limit > max_limit:
                raise ValueError(f"Chunker {chunker.spec!r} requires {limit} tokens, exceeding model limit {max_limit}")
        previous_limit = min(reduction.options["prev_tokens"], (limit - 1) // 2)
        title = prep.segments.title if prep.title_source not in UNEMBEDDED_TITLE_SOURCES else ""
        title_ids = tokenizer.encode(title, add_special_tokens=False) if reduction.options["title"] and title else []
        title_ids = title_ids[:(limit - previous_limit - 1) // 2]
        body_window = limit - len(title_ids) - previous_limit
        raw = dataclasses.replace(prep, preimage=prep.full_text)
        plan = _ref.plan_chunks(raw, tokenizer, f"fixed:{body_window}")
        previous = []
        chunks, inputs = [], []
        for chunk in plan.chunks:
            ids = tokenizer.encode(chunk.text, add_special_tokens=False)[:body_window]
            prefix = previous[-previous_limit:] if previous_limit else []
            text = tokenizer.decode(title_ids + prefix + ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            chunks.append(dataclasses.replace(chunk, text=text))
            inputs.append(title_ids + prefix + ids)
            previous = ids
        if chunker is not None and not chunker.is_default_for(default_limit):
            return PlannedChunks(
                chunks=chunks, max_body_tokens=body_window, chunker_spec=chunker.spec, stride=0,
                chunker_canonical=chunker.canonical, chunker_sha256=chunker.sha256,
            ), inputs
        return dataclasses.replace(plan, chunks=chunks), inputs

    def plan_window(
        self, entries: Mapping[int, _ref.Prepared], executor: Executor | None = None,
        plans: Mapping[int, Mapping[str, Any]] | None = None,
    ) -> Planned:
        """Start chunk planning for a window; embed_window waits for it, so planning overlaps the previous window.

        Only documents that want a vector are planned; the model is loaded on
        first use.

        Args:
            entries: The window's successfully prepared documents, keyed by
                their index in the window.
            executor: A thread pool to plan on; None plans synchronously.
            plans: Results already planned by worker processes:
                ``{index: {group label: (plan, inputs) or exception}}``.

        Returns:
            ``{group label: {index: Future}}``; each Future resolves to
            ``(plan, encoder inputs)`` or raises the planning error. Empty if
            no document wants a vector.
        """
        active = {index: prep for index, prep in entries.items() if prep.wants_vector and self.spec is not None}
        if not active:
            return {}
        if self.model is None:
            self._load()
        if plans is not None:
            def settle(result: Any) -> Future:
                """Wrap a worker result or exception in a completed Future."""
                future = Future()
                future.set_exception(result) if isinstance(result, Exception) else future.set_result(result)
                return future
            return {label: {index: settle(plans[index][label]) for index in active} for label in self.groups}
        submit = executor.submit if executor else _settled
        return {
            label: {index: submit(self._plan, prep, reductions[0], chunker) for index, prep in active.items()}
            for label, (chunker, reductions) in self.groups.items()
        }

    def encode_window(
        self, entries: Mapping[int, _ref.Prepared], executor: Executor | None = None,
    ) -> tuple[WindowVectors, dict[int, tuple[str, Exception]]]:
        """Plan and embed a window in one call.

        Args:
            entries: The prepared documents, keyed by window index.
            executor: A thread pool to plan on, or None.

        Returns:
            The result of :meth:`embed_window`.
        """
        return self.embed_window(self.plan_window(entries, executor))

    def embed_window(self, planned: Planned) -> tuple[WindowVectors, dict[int, tuple[str, Exception]]]:
        """Wait for each plan and embed all chunks of the window.

        With ``--threads`` the chunks of all documents are sorted by length
        (longest first) and embedded in batches of ``--batch-chunks``, which
        keeps padding low; in serial mode each document is a batch of its own.
        A failed batch marks every document in it as failed.

        Args:
            planned: The output of :meth:`plan_window`.

        Returns:
            ``(vectors, errors)``. ``vectors[index][group label]`` is
            ``(plan, chunk vectors)`` with vectors of shape ``(chunks, dim)``;
            ``errors[index]`` is ``(group label, exception)`` for the first
            failure of a document (in planning or embedding).
        """
        vectors, errors = defaultdict(dict), {}
        for label, tasks in planned.items():
            plans, inputs = {}, {}
            for index, task in tasks.items():
                try:
                    plans[index], inputs[index] = task.result()
                except Exception as exc:
                    errors.setdefault(index, (label, exc))
            plans = {index: plan for index, plan in plans.items() if index not in errors}
            slots = [(index, chunk_index, chunk) for index, plan in plans.items() for chunk_index, chunk in enumerate(plan.chunks)]
            if self.args.threads:
                slots.sort(key=lambda item: (
                    -(item[2].token_end - item[2].token_start), -len(item[2].text), item[0], item[1],
                ))
                steps = (slots[start:start + self.args.batch_chunks] for start in range(0, len(slots), self.args.batch_chunks))
            else:
                steps = ([(index, pos, chunk) for pos, chunk in enumerate(plan.chunks)] for index, plan in plans.items())
            gathered = {index: np.empty((len(plan.chunks), self.spec.dim), dtype=np.float32) for index, plan in plans.items()}
            for batch in steps:
                try:
                    with self.timing.measure("embed", len(batch), accelerator=True):
                        if self.direct is not None:
                            values = self.direct(
                                [inputs[index][pos] for index, pos, _ in batch],
                                self.args.batch_chunks if self.args.threads else 32,
                            )
                        else:
                            options = {"batch_size": self.args.batch_chunks} if self.args.threads else {}
                            values = self.model.encode(
                                [self.spec.doc_prefix + item[2].text for item in batch], normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=False, **options,
                            )
                        if values.shape != (len(batch), self.spec.dim) or not np.isfinite(values).all():
                            raise ValueError("Unexpected embedding shape or nonfinite chunk values")
                        for (index, pos, _), vector in zip(batch, values, strict=True):
                            gathered[index][pos] = vector
                except Exception as exc:
                    for index, _, _ in batch:
                        errors.setdefault(index, (label, exc))
            for index, plan in plans.items():
                if index not in errors:
                    vectors[index][label] = (plan, gathered[index])
        return vectors, errors

    def pack_all(
        self, prep: _ref.Prepared, groups: Mapping[str, tuple[Plan, np.ndarray]],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Produce every output of one document.

        For each variant whose group has chunk vectors, the reduction is
        applied and the card packed and signed (:meth:`pack_vector`). A
        document without vectors (it wants none, or this is a no-embed run)
        gets an unembedded card, unless the model has no card profile.

        Args:
            prep: The prepared document.
            groups: The document's chunk vectors, ``{group label: (plan, vectors)}``.

        Returns:
            ``(results, caches)``. ``results`` maps each output key to an
            :func:`encode_result` dict. With ``--keep-chunk-vectors``,
            ``caches`` maps each group label to the document's cache entry
            (base64 ``chunks``, ``spans``, ``limit``, ``counts``, ``spec`` and
            ``chunker`` provenance); otherwise it is empty.
        """
        results, caches = {}, {}
        for _, reduction, cache_key, output_key in self.variants:
            grouped = groups.get(cache_key)
            if grouped is None:
                if self.spec is None or self.spec.profile:
                    card, meta = _ref.pack_and_sign(
                        prep, b"", {"embedding_mode": "none"}, self.args, include_preimage=self.args.include_preimage,
                        signing=self.signing, record_title_source=True,
                    )
                    results[output_key] = encode_result(card, meta, None)
                continue
            plan, chunks = grouped
            spans = [(chunk.token_start, chunk.token_end) for chunk in plan.chunks]
            vector = reduction.reduce(chunks, plan.token_counts, spans=spans)
            results[output_key] = self.pack_vector(prep, plan, vector, reduction)
            if self.args.keep_chunk_vectors and cache_key not in caches:
                chunker_meta = None
                if isinstance(plan, PlannedChunks):
                    chunker_meta = {
                        "spec": plan.spec, "stride": plan.stride,
                        "canonical": plan.chunker_canonical, "sha256": plan.chunker_sha256,
                        "splitter_version": plan.splitter_version,
                        "fallbacks": plan.fallbacks, "boundary_shifts": plan.boundary_shifts,
                    }
                caches[cache_key] = {
                    "chunks": encode_array(chunks), "spans": _span_metadata(plan),
                    "limit": plan.max_body_tokens, "counts": plan.token_counts,
                    "spec": plan.spec, "chunker": chunker_meta,
                }
        return results, caches

    def pack_vector(
        self, prep: _ref.Prepared, plan: Plan, vector: np.ndarray, reduction: Reduction, *,
        preimage_sha: str | None = None,
    ) -> dict[str, Any]:
        """Pack and sign one document vector as a card.

        The vector is truncated to ``--card-dim`` (and renormalised) if that
        is narrower than the model, converted to float16, and described in
        the card's embedding policy: chunking (spec, stride, fallbacks, ...),
        reduction, MRL dimensions, precision, encoder input mode and document prefix.

        Args:
            prep: The prepared document.
            plan: The chunk plan the vector came from.
            vector: The full-width, normalised document vector.
            reduction: The reduction that produced it.
            preimage_sha: The preimage's SHA-256, for documents restored from a
                template whose preimage text is not kept (``mintkit reduce``).

        Returns:
            An :func:`encode_result` dict with the card, its sidecar and the
            full-width vector; for models without a card profile, only
            ``{"vector": ...}``.
        """
        full = encode_array(vector)
        if not self.spec.profile:
            return {"vector": full}
        dim = self.args.card_dim or self.spec.dim
        stored = normalize(vector[:dim]) if dim != self.spec.dim else vector
        embedding = _ref.vector_to_f16le(stored)
        policy = _ref.embedding_policy_meta(self.spec.name, plan, stored, embedding, prep.preimage, recipe=_ref.PREIMAGE_RECIPE_V2)
        if preimage_sha is not None:
            policy["source_text_sha256"] = preimage_sha
        if isinstance(plan, PlannedChunks):
            policy["chunking"]["spec"] = plan.spec
            policy["chunking"]["stride"] = plan.stride
            if plan.chunker_canonical is not None:
                policy["chunking"]["canonical"] = plan.chunker_canonical
            if plan.chunker_sha256:
                policy["chunking"]["sha256"] = plan.chunker_sha256
            policy["chunking"]["splitter_version"] = plan.splitter_version
            policy["chunking"]["fallbacks"] = plan.fallbacks
            policy["chunking"]["boundary_shifts"] = plan.boundary_shifts
            policy["pooling"] = (
                f"Producer-choice provisional reduction: {plan.spec} chunks "
                f"(max {plan.max_body_tokens} body tokens); "
                "encode each chunk with normalize_embeddings=True; token-count weighted mean; final L2 normalize"
            )
        if not reduction.is_default_mean_tokw:
            policy.pop("pooling", None)
            policy.update(reduction=reduction.canonical, reduction_sha256=reduction.sha256)
            if reduction.name == "ctxprefix":
                digest = hashlib.sha256()
                for chunk in plan.chunks:
                    text = chunk.text.encode()
                    digest.update(len(text).to_bytes(8, "little"))
                    digest.update(text)
                policy["chunk_inputs_sha256"] = digest.hexdigest()
        policy["mrl"] = {"native_dim": self.spec.dim, "card_dim": dim, "mrl_trained": self.spec.mrl}
        policy["precision"] = self.precision
        policy["encoder_inputs"] = "planned-token-ids" if self.uses_direct_ids() else "decoded-chunk-text"
        if self.spec.doc_prefix:
            policy["document_prefix"] = self.spec.doc_prefix
        card, meta = _ref.pack_and_sign(
            prep, embedding, policy, self.args, signing=self.signing,
            include_preimage=self.args.include_preimage, record_title_source=True,
        )
        if preimage_sha is not None and not self.args.include_preimage:
            meta["text_segments"]["embedding_preimage_sha256"] = preimage_sha
        if self.args.threads:
            meta["embedding_batching"] = {"batch_chunks": self.args.batch_chunks, "length_sorted": True, "sort_window": self.args.sort_window}
        return encode_result(card, meta, full)


def encode_array(value: np.ndarray) -> str:
    """Encode an array for the JSON journal.

    Args:
        value: Any array; it is converted to little-endian float32 and flattened.

    Returns:
        The raw bytes as base64 ASCII.
    """
    return base64.b64encode(np.asarray(value, dtype="<f4").tobytes()).decode("ascii")


def decode_array(value: str) -> np.ndarray:
    """Decode an array written by :func:`encode_array`.

    Args:
        value: The base64 text.

    Returns:
        A flat, read-only little-endian float32 array.
    """
    return np.frombuffer(base64.b64decode(value), dtype="<f4")


def encode_result(card: bytes, meta: dict[str, Any], vector: str | None) -> dict[str, Any]:
    """Bundle one output of a document for the journal.

    Args:
        card: The packed, signed card.
        meta: Its sidecar metadata.
        vector: The full-width vector from :func:`encode_array`, or None.

    Returns:
        ``{"card": base64 card, "meta": meta, "vector": vector}``.
    """
    return {"card": base64.b64encode(card).decode("ascii"), "meta": meta, "vector": vector}
