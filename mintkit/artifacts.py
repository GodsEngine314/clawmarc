"""Stream document and chunk vectors to NumPy files and TSV indexes."""

from __future__ import annotations

import argparse
import base64
import csv
import json
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, TextIO

import numpy as np

from .produce import decode_array
from .store import CardWriter

if TYPE_CHECKING:
    from _csv import Writer

    from .chunking import Chunker
    from .models import ModelSpec
    from .reductions import Reduction


def tsv(stream: TextIO) -> Writer:
    """Create a tab-separated CSV writer with Unix line endings.

    Args:
        stream: A text stream opened with ``newline=""``.

    Returns:
        A ``csv.writer`` on the stream.
    """
    return csv.writer(stream, delimiter="\t", lineterminator="\n")


class MatrixWriter:
    """Stream float32 rows to a raw file, then publish them as a ``.npy`` matrix on a clean exit.

    Rows go to a sibling ``.raw`` file while writing, so the row count does
    not need to be known up front. If the ``with`` block raises, the raw
    file is left behind and no ``.npy`` is written.
    """

    def __init__(self, path: Path, dimension: int) -> None:
        """Configure the writer; the staging file is opened in ``__enter__``.

        Args:
            path: The ``.npy`` file to publish.
            dimension: The width of every row.
        """
        self.path = path
        self.dimension = dimension
        self.count = 0
        self.raw = path.with_suffix(".raw")

    def __enter__(self) -> Self:
        """Open the raw staging file.

        Returns:
            This writer.
        """
        self.stream = self.raw.open("wb")
        return self

    def append(self, array: np.ndarray) -> None:
        """Append one vector or a block of vectors.

        Args:
            array: Anything reshapeable to ``(-1, dimension)``; it is stored
                as little-endian float32.
        """
        array = np.asarray(array, dtype="<f4").reshape(-1, self.dimension)
        self.stream.write(array.tobytes())
        self.count += len(array)

    def __exit__(self, exc_type: type[BaseException] | None, *_: object) -> None:
        """Close the staging file and, on success, convert it to ``.npy`` and delete it.

        Args:
            exc_type: The exception type raised in the ``with`` block, if any.
        """
        self.stream.close()
        if exc_type is None:
            shape = (self.count, self.dimension)
            if self.count:
                values = np.memmap(self.raw, dtype="<f4", mode="r", shape=shape)
                with self.path.open("wb") as stream:
                    np.lib.format.write_array(stream, values, allow_pickle=False)
                del values
            else:
                np.save(self.path, np.empty(shape, dtype="<f4"), allow_pickle=False)
            self.raw.unlink()


class OutputWriter:
    """Write one (model, chunker, reduction) output: signed cards and/or a full-width vector matrix.

    Cards go to ``<root>/cards/<output_key>`` through a :class:`CardWriter`
    when the model has a card profile (or for no-embed runs). Full-width
    vectors go to ``<root>/vectors/<output_key>/docs.f32.npy`` with a
    ``docs.ids.tsv`` mapping each matrix row to its document and card.
    """

    def __init__(
        self, stack: ExitStack, root: Path, spec: ModelSpec | None, reduction: Reduction,
        args: argparse.Namespace, *, output_key: str | None = None, chunker: Chunker | None = None,
    ) -> None:
        """Create the output's writers and its manifest description.

        Args:
            stack: An ExitStack that owns the writers' files; they are
                finalised when it closes.
            root: The directory to create ``cards/`` and ``vectors/`` under
                (a temporary directory, moved into the run when complete).
            spec: The model, or None for a no-embed run (cards only).
            reduction: The reduction this output holds.
            args: The mint settings; ``layout``, ``shard_size`` and ``card_dim`` are used.
            output_key: The relative output path; defaults to the reduction label.
            chunker: The non-default chunker of this output, recorded in its description.
        """
        self.spec = spec
        self.cards = None
        self.matrix = None
        rel = Path(output_key or reduction.label)
        if spec is None or spec.profile:
            self.cards = stack.enter_context(CardWriter(root / "cards" / rel, layout=args.layout, shard_size=args.shard_size))
        if spec is not None:
            directory = root / "vectors" / rel
            directory.mkdir(parents=True)
            self.matrix = stack.enter_context(MatrixWriter(directory / "docs.f32.npy", spec.dim))
            stream = stack.enter_context((directory / "docs.ids.tsv").open("w", encoding="utf-8", newline=""))
            self.ids = tsv(stream)
            self.ids.writerow(("ordinal", "doc_id", "card_id"))
        self.description = {
            "model": spec.name if spec else None, "profile": spec.profile if spec else 0,
            "reduction": reduction.canonical, "reduction_sha256": reduction.sha256,
            "card_dim": (args.card_dim or spec.dim) if spec else None,
            "native_dim": spec.dim if spec else None, "mrl_trained": spec.mrl if spec else False,
            "layout": args.layout if self.cards is not None else "vectors",
        }
        if chunker is not None:
            self.description.update(
                chunker=chunker.canonical, chunker_sha256=chunker.sha256,
                chunker_label=chunker.label, chunker_spec=chunker.spec,
            )

    def append(self, doc_id: str, item: dict[str, Any]) -> None:
        """Store one document's results.

        Args:
            doc_id: The document id.
            item: The journal result for this output, from
                :func:`produce.encode_result`: an optional base64 ``card`` with
                its sidecar ``meta``, and ``vector`` (a base64 float32 array or None).
        """
        card_id = ""
        if "card" in item:
            self.cards.append(doc_id, base64.b64decode(item["card"]), item["meta"])
            card_id = item["meta"]["cxcc"]["card_id"]
        if item["vector"] is not None:
            self.ids.writerow((self.matrix.count, doc_id, card_id))
            self.matrix.append(decode_array(item["vector"]))

    def result(self) -> dict[str, Any]:
        """Return the manifest entry for this output.

        Returns:
            The description (model, profile, reduction, dimensions, layout and
            chunker if any) plus the ``cards`` count, the ``shards`` list and
            the ``vectors`` count.
        """
        return self.description | {
            "cards": self.cards.count if self.cards else 0,
            "shards": self.cards.shards if self.cards else [],
            "vectors": self.matrix.count if self.matrix else 0,
        }


class CacheWriter:
    """Write a chunk-vector cache, the input of ``mintkit reduce``.

    Files:

    * ``chunks.f32.npy``: every chunk vector, documents in journal order.
    * ``documents.jsonl``: per document, its id, its Prepared template, the
      first row (``start``) and number (``count``) of its chunk vectors,
      the chunk token counts, the body token limit and, when known, the token
      spans and the chunker that planned them.
    * ``chunks.index.tsv``: per chunk, its document ordinal, position, token
      span and count, section path, kind and character span.

    ``doc_ordinal`` is the document's position in the checkpoint journal,
    which counts failed documents; ``documents.jsonl`` skips them. Once a
    document has failed, ``doc_ordinal`` is therefore not the line number of
    the document in ``documents.jsonl``: join the two on ``doc_id`` or on
    the ``start``/``count`` rows instead.
    """

    def __init__(self, stack: ExitStack, directory: Path, dimension: int) -> None:
        """Create the cache directory and its three files.

        Args:
            stack: An ExitStack that owns the files.
            directory: The cache directory to create; it must not exist yet.
            dimension: The chunk vector width.
        """
        directory.mkdir(parents=True)
        self.matrix = stack.enter_context(MatrixWriter(directory / "chunks.f32.npy", dimension))
        self.templates = stack.enter_context((directory / "documents.jsonl").open("w", encoding="utf-8"))
        self.index = tsv(stack.enter_context((directory / "chunks.index.tsv").open("w", encoding="utf-8", newline="")))
        self.index.writerow(("doc_ordinal", "chunk_idx", "token_start", "token_end", "tokens", "section_path", "kind", "char_start", "char_end"))

    def append(
        self, sequence: int, doc_id: str, template: dict[str, Any], cache: dict[str, Any] | None,
    ) -> None:
        """Record one document and its chunk vectors.

        Args:
            sequence: The document's ordinal in the journal, failed documents
                included (so it can run ahead of the ``documents.jsonl`` line).
            doc_id: The document id.
            template: The document's Prepared template, from
                :func:`produce.prepared_template`.
            cache: The document's cache entry from :meth:`Producer.pack_all`
                (base64 ``chunks``, ``spans``, ``counts``, ``limit``, ``spec``,
                ``chunker``), or None if it has no vectors in this group.
        """
        count = len(cache["counts"]) if cache else 0
        row = {
            "doc_id": doc_id, "template": template, "start": self.matrix.count, "count": count,
            "counts": cache["counts"] if cache else [], "limit": cache["limit"] if cache else 0,
        }
        if cache:
            row["spans"] = [[span["token_start"], span["token_end"]] for span in cache["spans"]]
            if cache.get("spec") is not None:
                row["spec"] = cache["spec"]
            if cache.get("chunker") is not None:
                row["chunker"] = cache["chunker"]
        self.templates.write(json.dumps(row, ensure_ascii=False) + "\n")
        if not count:
            return
        self.matrix.append(decode_array(cache["chunks"]))
        for index, (span, tokens) in enumerate(zip(cache["spans"], cache["counts"], strict=True)):
            start, end = span["char_span"] if span["char_span"] is not None else ("", "")
            self.index.writerow((
                sequence, index, span["token_start"], span["token_end"], tokens,
                json.dumps(span["section_path"]), span["kind"], start, end,
            ))
