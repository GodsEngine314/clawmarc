"""Resolve independent embedding reductions and context-prefix settings."""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from ._ref import reduce_mean_tokw


class Method(NamedTuple):
    """A registered reduction method.

    Attributes:
        defaults: The method's options with their default values; the type
            of each default is also the type user values are parsed as.
        reducer: The pooling operation that implements it (``ctxprefix``
            changes the encoder inputs and then pools like ``mean_tokw``).
    """
    defaults: dict[str, Any]
    reducer: str


REGISTRY = {
    "mean_tokw": Method({"weights": "tokens"}, "mean_tokw"),
    "mean": Method({}, "mean"),
    "max": Method({}, "max"),
    "head": Method({"decay": 0.9}, "head"),
    "ema": Method({"alpha": 0.5, "order": "forward"}, "ema"),
    "ctxprefix": Method({"prev_tokens": 64, "title": 1}, "mean_tokw"),
}


@dataclass(frozen=True)
class Reduction:
    """A parsed reduction spec: how chunk vectors are combined into one document vector.

    Attributes:
        name: The method name, a key of :data:`REGISTRY`.
        options: Every option of the method, with defaults filled in.
    """
    name: str
    options: dict[str, Any]

    @property
    def canonical(self) -> dict[str, Any]:
        """The canonical dict that identifies this reduction in manifests and card policies.

        mean_tokw's default ``weights=tokens`` is left out so the labels of
        runs made before that option existed stay the same.
        """
        options = {
            key: value for key, value in self.options.items()
            if not (self.name == "mean_tokw" and key == "weights" and value == "tokens")
        }
        return {"name": self.name, "version": 1, **options}

    @property
    def sha256(self) -> str:
        """The hex SHA-256 of the canonical dict as compact, key-sorted JSON."""
        encoded = json.dumps(self.canonical, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    @property
    def label(self) -> str:
        """A directory-safe label: the name and the first six hex digits of the hash (``ema-1a2b3c``)."""
        return f"{self.name}-{self.sha256[:6]}"

    @property
    def context_label(self) -> str:
        """How chunk inputs are built: this reduction's label for ctxprefix, ``independent`` otherwise.

        Reductions with the same context label share chunk vectors, so they
        are embedded once and reduced several times.
        """
        return self.label if self.name == "ctxprefix" else "independent"

    @property
    def chunking_label(self) -> str:
        """Alias of context_label from before the chunker axis; nothing in mintkit calls it any more."""
        return self.context_label

    def chunking_label_for(self, chunker_label: str | None = None) -> str:
        """Build the chunk-cache key for this reduction under a chunker.

        Args:
            chunker_label: The chunker's label, or None for the default chunker.

        Returns:
            ``<chunker_label>/<context_label>``, or just the context label for
            the default chunker (the legacy layout).
        """
        return f"{chunker_label}/{self.context_label}" if chunker_label else self.context_label

    @property
    def is_default_mean_tokw(self) -> bool:
        """True for mean_tokw with ``weights=tokens``, the reference pooling."""
        return self.name == "mean_tokw" and self.options.get("weights", "tokens") == "tokens"

    def reduce(
        self,
        chunks: np.ndarray,
        counts: list[int],
        spans: Sequence[tuple[int, int]] | None = None,
    ) -> np.ndarray:
        """Combine one document's chunk vectors into a single L2-normalised vector.

        Methods:

        * ``mean_tokw`` (and ``ctxprefix``): mean weighted by each chunk's
          token count; with ``weights=new`` each chunk is weighted only by the
          tokens no earlier chunk covered (for overlapping chunkers).
        * ``mean`` / ``max``: element-wise mean or maximum.
        * ``head``: weighted mean with weight ``decay ** position``, favouring
          the first chunks.
        * ``ema``: exponential moving average ``state = (1 - alpha) * state +
          alpha * vector`` over the chunks, forward or in reverse order.

        Args:
            chunks: The chunk vectors, shape ``(chunk count, dim)``.
            counts: Each chunk's body token count.
            spans: Each chunk's ``(token_start, token_end)``; required for
                ``mean_tokw`` with ``weights=new``.

        Returns:
            The document vector, shape ``(dim,)``, with unit L2 norm.

        Raises:
            ValueError: If spans are needed but missing, or the result has a
                zero or nonfinite norm.
        """
        operation = REGISTRY[self.name].reducer
        if operation == "mean_tokw":
            if self.options.get("weights", "tokens") == "new":
                if spans is None:
                    raise ValueError("mean_tokw:weights=new requires chunk token spans")
                new_counts = []
                prev_end = 0
                for index, (start, end) in enumerate(spans):
                    covered_start = start if index == 0 else max(start, prev_end)
                    new_counts.append(max(0, end - covered_start))
                    prev_end = max(prev_end, end)
                return reduce_mean_tokw(chunks, new_counts)
            return reduce_mean_tokw(chunks, counts)
        if operation == "mean":
            return normalize(chunks.mean(axis=0))
        if operation == "max":
            return normalize(chunks.max(axis=0))
        if operation == "head":
            positions = np.arange(len(chunks), dtype=np.float32)
            return normalize(np.average(chunks, axis=0, weights=self.options["decay"] ** positions))
        ordered = chunks if self.options["order"] == "forward" else chunks[::-1]
        alpha = self.options["alpha"]
        state = ordered[0]
        for vector in ordered[1:]:
            state = (1 - alpha) * state + alpha * vector
        return normalize(state)


def normalize(vector: np.ndarray) -> np.ndarray:
    """L2-normalise vectors along the last axis.

    Args:
        vector: A vector, or a matrix of row vectors.

    Returns:
        The input divided by its norm(s), same shape.

    Raises:
        ValueError: If any norm is zero or not finite.
    """
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("Cannot normalize a zero or nonfinite vector")
    return vector / norm


def parse_reductions(specs: list[str]) -> list[Reduction]:
    """Parse ``--reductions`` specs.

    A spec is a method name, optionally followed by ``:key=value,...``, such
    as ``ema:alpha=0.3,order=reverse`` or ``mean_tokw:weights=new``. Specs
    that resolve to the same canonical reduction are kept once.

    Args:
        specs: The reduction specs.

    Returns:
        The reductions, in first-seen order.

    Raises:
        ValueError: For an unknown method, an unknown or repeated option, or
            an out-of-range value (``alpha``/``decay`` outside (0, 1], an
            unknown ``order`` or ``weights``, ``title`` not 0/1, negative
            ``prev_tokens``).
    """
    reductions = {}
    for spec in specs:
        name, separator, raw = spec.partition(":")
        if name not in REGISTRY:
            raise ValueError(f"Unknown reduction {name!r}")
        options = REGISTRY[name].defaults.copy()
        seen = set()
        for assignment in raw.split(",") if separator else ():
            key, equals, value = assignment.partition("=")
            if not equals or key not in options or key in seen:
                raise ValueError(f"Invalid parameter {assignment!r} in {spec!r}")
            seen.add(key)
            options[key] = type(options[key])(value)
        for key in ("alpha", "decay"):
            if key in options and (not math.isfinite(options[key]) or not 0 < options[key] <= 1):
                raise ValueError(f"{key} must be in (0, 1]")
        if options.get("order", "forward") not in {"forward", "reverse"}:
            raise ValueError("EMA order must be forward or reverse")
        if options.get("weights", "tokens") not in {"tokens", "new"}:
            raise ValueError("mean_tokw weights must be tokens or new")
        if options.get("title", 0) not in {0, 1} or options.get("prev_tokens", 0) < 0:
            raise ValueError("Context prefix requires title=0 or 1 and prev_tokens >= 0")
        reduction = Reduction(name, options)
        reductions[reduction.label] = reduction
    return list(reductions.values())
