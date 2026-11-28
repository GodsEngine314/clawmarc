"""Represent native card vectors as a strided matrix or export packed copies."""

import csv
import os
import struct
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from .._ref import ARENA_BYTES, CARD_BYTES, HEADER_BYTES
from ..operations import iter_cards, read_run, variants
from ..store import _vector_bytes


def index_rows(root: Path, output: dict[str, Any]) -> Iterator[dict[str, str]]:
    """Read a card output's index rows in ordinal order.

    Args:
        root: The output's card directory.
        output: The output's manifest entry (``files`` layout: one
            ``index.tsv``; ``shards``: each shard's index file in turn).

    Yields:
        Each row as a dict (``ordinal``, ``doc_id``, ``card_id``,
        ``object_sha256``, ``tokens``, ``chunks``).
    """
    paths = [root / "index.tsv"] if output["layout"] == "files" else [root / shard["index"] for shard in output["shards"]]
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream, delimiter="\t")


def card_rows(root: Path, output: dict[str, Any]) -> Iterator[tuple[dict[str, str], bytes]]:
    """Read a card output's index rows together with their cards.

    Args:
        root: The output's card directory.
        output: The output's manifest entry.

    Yields:
        ``(index row, card bytes)`` in ordinal order.

    Raises:
        ValueError: If there are more rows than cards or vice versa.
    """
    yield from zip(index_rows(root, output), iter_cards(root, output), strict=True)


class CardMatrix:
    """Expose eligible rows of native shards in their packed-export order.

    The vectors are read in place from the memory-mapped shard files: a
    card's vector starts right after its header, so the vectors of a shard
    form a strided float16 matrix with a stride of one card. Cards without
    an embedding profile are skipped, so row numbers match
    :func:`export_variant`'s ordinals.

    Attributes:
        shape: ``(rows with a vector, dimension)``.
        paths: The mapped shard files.
    """

    def __init__(self, root: Path, output: dict[str, Any], dimension: int) -> None:
        """Map each non-empty shard's vectors as a strided view.

        Args:
            root: The output's card directory.
            output: The output's manifest entry (shards layout).
            dimension: The number of components to expose (at most the card's vector width).
        """
        self.segments = []
        self.paths = []
        row_count = 0
        for shard in output["shards"]:
            path = root / shard["path"]
            if not shard["cards"]:
                continue
            raw = np.memmap(path, dtype=np.uint8, mode="r")
            n = shard["cards"]
            profile = np.ndarray((n,), dtype="<u2", buffer=raw, offset=0x304, strides=(CARD_BYTES,))
            selected = profile != 0
            rows = np.ndarray((n, dimension), dtype="<f2", buffer=raw, offset=HEADER_BYTES, strides=(CARD_BYTES, 2))
            self.segments.append((rows, None if selected.all() else np.flatnonzero(selected)))
            self.paths.append(path)
            row_count += int(selected.sum())
        self.shape = row_count, dimension

    def blocks(self, block_size: int) -> Iterator[tuple[int, np.ndarray]]:
        """Iterate over the matrix in blocks, shard by shard.

        Args:
            block_size: The maximum number of rows per block.

        Yields:
            ``(ordinal of the first row, block)``; a block is a strided view,
            or a copy when the shard has cards without vectors.
        """
        offset = 0
        for matrix, selected in self.segments:
            size = len(matrix) if selected is None else len(selected)
            for start in range(0, size, block_size):
                stop = min(size, start + block_size)
                yield offset + start, matrix[start:stop] if selected is None else matrix[selected[start:stop]]
            offset += size


def write_strided(path: Path, matrix: np.ndarray) -> np.ndarray:
    """Lay vectors out like card shards, for a fair memory-mapped baseline.

    Each row is written at a card's vector offset in a file of
    ``rows * CARD_BYTES`` bytes, so the ``mmap`` backend reads synthetic or
    truncated vectors with the same access pattern as real shards. Vectors
    too wide for a card's arena (vector-only models such as jina-v4 at 2048
    dimensions) get records of the next multiple of ``CARD_BYTES`` that
    holds them.

    Args:
        path: The file to create.
        matrix: The vectors, shape ``(rows, dim)``; stored as float16.

    Returns:
        A strided float16 view of shape ``(rows, dim)`` on the file.
    """
    n, dim = matrix.shape
    stride = CARD_BYTES if dim * 2 <= ARENA_BYTES else -(-(HEADER_BYTES + dim * 2) // CARD_BYTES) * CARD_BYTES
    records = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n * stride,))
    rows = np.ndarray((n, dim), dtype="<f2", buffer=records, offset=HEADER_BYTES, strides=(stride, 2))
    for start in range(0, n, 8192):
        rows[start:start + 8192] = matrix[start:start + 8192]
    records.flush()
    return rows


def advisory_evict(paths: Iterable[Path | str]) -> bool:
    """Ask the OS to drop files from the page cache, for cold-start timing.

    Uses ``posix_fadvise(POSIX_FADV_DONTNEED)``, which is advisory: the kernel
    may keep pages it cannot drop.

    Args:
        paths: The files to evict.

    Returns:
        True if the advice was given for every file; False if it is not
        supported, there are no paths, or a file could not be opened.
    """
    advice = getattr(os, "POSIX_FADV_DONTNEED", None)
    if advice is None or not hasattr(os, "posix_fadvise") or not paths:
        return False
    try:
        for path in paths:
            with Path(path).open("rb") as stream:
                os.posix_fadvise(stream.fileno(), 0, 0, advice)
    except OSError:
        return False
    return True


def export_variant(root: Path, output: dict[str, Any], directory: Path) -> np.ndarray:
    """Export the vectors and header columns of one card output.

    Only cards with an embedded vector are exported. Files written to
    ``directory``:

    * ``docs.f16.npy``: the vectors, shape ``(cards with a vector, dim)``.
    * ``profile_id.npy``, ``arena_class.npy``, ``flags.npy``: those card
      header fields, one entry per exported card.
    * ``docs.ordinal.tsv``: per exported row, its ordinal, document id,
      card id and the card's ordinal in the output.

    Args:
        root: The output's card directory.
        output: The output's manifest entry; ``card_dim`` and ``vectors``
            are read from it when present, else found by scanning the cards.
        directory: The export directory (created if needed).

    Returns:
        The memory-mapped float16 vector matrix.

    Raises:
        ValueError: If the number of exported vectors differs from the manifest.
    """
    directory.mkdir(parents=True, exist_ok=True)
    dim = output.get("card_dim")
    if dim is None:
        for _, card in card_rows(root, output):
            if vector := _vector_bytes(card):
                dim = len(vector) // 2
                break
    dim = dim or 0
    count = output.get("vectors")
    if count is None:
        count = sum(bool(_vector_bytes(card)) for _, card in card_rows(root, output))
    documents = np.lib.format.open_memmap(directory / "docs.f16.npy", mode="w+", dtype="<f2", shape=(count, dim))
    fields = {
        "profile_id": np.lib.format.open_memmap(directory / "profile_id.npy", mode="w+", dtype="<u2", shape=(count,)),
        "arena_class": np.lib.format.open_memmap(directory / "arena_class.npy", mode="w+", dtype="u1", shape=(count,)),
        "flags": np.lib.format.open_memmap(directory / "flags.npy", mode="w+", dtype="<u4", shape=(count,)),
    }
    position = 0
    with (directory / "docs.ordinal.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("ordinal", "doc_id", "card_id", "card_ordinal"))
        for row, card in card_rows(root, output):
            vector = _vector_bytes(card)
            if not vector:
                continue
            documents[position] = np.frombuffer(vector, dtype="<f2")
            fields["profile_id"][position] = struct.unpack_from("<H", card, 0x304)[0]
            fields["arena_class"][position] = card[0x00A]
            fields["flags"][position] = struct.unpack_from("<I", card, 0x00C)[0]
            writer.writerow((position, row["doc_id"], row["card_id"], row["ordinal"]))
            position += 1
    if position != count:
        raise ValueError(f"Exported {position} vectors, expected {count}")
    documents.flush()
    for array in fields.values():
        array.flush()
    return documents


def export_run(
    directory: Path, model: str | None = None, reduction: str | None = None, chunker: str | None = None,
) -> int:
    """Export every matching card output of a run to ``export/<model>/<label>``.

    Args:
        directory: A complete run directory.
        model: Only this model alias, or None for all.
        reduction: Only this reduction, or None for all.
        chunker: Only this chunker, or None for all.

    Returns:
        The total number of vectors exported.
    """
    run = read_run(directory)
    count = 0
    for alias, label, root, output in variants(directory, run, model=model, reduction=reduction, chunker=chunker):
        if output["layout"] == "vectors":
            continue
        exported = export_variant(root, output, directory / "export" / alias / label)
        count += len(exported)
    return count
