"""Mint additional independent reductions from persisted chunk vectors."""

from __future__ import annotations

import json
import shutil
import tempfile
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _ref, manifest
from .artifacts import OutputWriter
from .checkpoint import exclusive_run
from .chunking import PlannedChunks, parse_chunker
from .models import ModelSpec
from .operations import read_run
from .produce import Producer, encode_result, restore_template
from .sources._io import sha256_file
from .timing import Timing

if TYPE_CHECKING:
    from .chunking import Chunker
    from .reductions import Reduction


def _discover_caches(run_dir: Path, alias: str) -> list[tuple[str | None, Path]]:
    """Find a model's independent (non-ctxprefix) chunk caches.

    The default chunker's cache is ``chunks/<alias>/independent``; every
    other chunker's is ``chunks/<alias>/<chunker label>/independent``. Only
    directories with a ``documents.jsonl`` count.

    Args:
        run_dir: The run directory.
        alias: The model alias.

    Returns:
        ``(chunker label, cache directory)`` pairs, with None as the label
        of the default chunker's cache (listed first).
    """
    root = run_dir / "chunks" / alias
    found: list[tuple[str | None, Path]] = []
    legacy = root / "independent"
    if (legacy / "documents.jsonl").is_file():
        found.append((None, legacy))
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name != "independent":
                candidate = child / "independent"
                if (candidate / "documents.jsonl").is_file():
                    found.append((child.name, candidate))
    return found


def _cache_chunker(directory: Path) -> Chunker | None:
    """Recover the chunker that produced a chunk cache.

    Rows are read until one records a chunker spec, or until the first row
    with chunks (if it has no chunker, none of the rows will).

    Args:
        directory: The cache directory.

    Returns:
        The parsed chunker, or None if the cache does not record one.
    """
    with (directory / "documents.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("chunker") and row["chunker"].get("spec"):
                return parse_chunker(row["chunker"]["spec"])
            if row.get("count"):
                break
    return None


def reduce_run(
    run_dir: Path, reductions: list[Reduction], model: str | None = None, chunker: str | None = None,
) -> None:
    """Add new reductions to a finished run from its chunk caches, without re-encoding.

    For every matching model and chunk cache, the reductions the run does
    not have yet are computed from the cached chunk vectors, packed, signed
    and added to the run; the manifest and runs index are updated after each
    cache. The run is locked throughout, and its schema and content policy
    files must be unchanged since minting.

    Args:
        run_dir: A complete run minted with ``--keep-chunk-vectors``.
        reductions: The reductions to add; ctxprefix is not allowed, since it
            changes the encoder inputs.
        model: Only this model alias, or None for all models.
        chunker: Only caches of this chunker (label, spec or name; ``default``
            or ``fixed`` for the default chunker), or None for all.

    Raises:
        ValueError: For ctxprefix, changed input files, an invalid alias, a
            model without a chunk cache, or if nothing matched the selection.
    """
    if any(reduction.name == "ctxprefix" for reduction in reductions):
        raise ValueError("ctxprefix changes encoder inputs; use mint to create its chunk cache")
    with exclusive_run(run_dir):
        run = read_run(run_dir)
        args = Namespace(**run["config"])
        for name, digest in run.get("input_sha256", {}).items():
            if sha256_file(Path(getattr(args, name))) != digest:
                raise ValueError(f"Run {name} changed since minting")
        matched = False
        for alias, output in run["outputs"].items():
            if model is not None and alias != model:
                continue
            model_config = run["config"].get("model_specs", {}).get(alias)
            if not model_config:
                continue
            if not alias.replace("-", "").replace("_", "").isalnum():
                raise ValueError(f"Invalid model alias {alias!r}")
            caches = _discover_caches(run_dir, alias)
            if not caches:
                raise ValueError(f"{alias} has no independent chunk cache; mint with --keep-chunk-vectors")
            for prefix, directory in caches:
                cached_chunker = _cache_chunker(directory) if prefix else None
                if chunker is not None:
                    accepted = {"default", "fixed"} if prefix is None else {
                        prefix,
                        cached_chunker.spec if cached_chunker else None,
                        cached_chunker.name if cached_chunker else None,
                    }
                    if chunker not in accepted:
                        continue
                missing = [
                    red for red in reductions
                    if (f"{prefix}/{red.label}" if prefix else red.label) not in output["reductions"]
                ]
                if missing:
                    _mint_cached(
                        run_dir, alias, ModelSpec(**model_config), args, directory, missing, output,
                        chunker_prefix=prefix, chunker=cached_chunker,
                    )
                    manifest.write_manifest(run_dir, run)
                    manifest.append_run_index(run_dir, run)
                matched = True
        if not matched:
            raise ValueError("No cached model matched the selection")


def _plan_from_row(row: dict[str, Any]) -> _ref.ChunkPlan:
    """Rebuild a document's chunk plan from its chunk-cache row.

    The chunks have empty text but their original token spans (or, for old
    caches without spans, consecutive spans from the token counts). The
    plan is a :class:`PlannedChunks` with the recorded chunker provenance
    when the cache has it, and a reference ChunkPlan for the default fixed chunker.

    Args:
        row: A ``documents.jsonl`` row with ``counts``, ``limit`` and
            optionally ``spans``, ``spec`` and ``chunker``.

    Returns:
        The rebuilt plan, so the card's chunking policy matches the original run.
    """
    raw_spans = row.get("spans")
    chunks = []
    if raw_spans and len(raw_spans) == len(row["counts"]):
        for start, end in raw_spans:
            chunks.append(_ref.Chunk("", start, end))
    else:
        position = 0
        for count in row["counts"]:
            chunks.append(_ref.Chunk("", position, position + count))
            position += count
    chunker_meta = row.get("chunker")
    if chunker_meta is not None:
        return PlannedChunks(
            chunks=chunks,
            max_body_tokens=row["limit"],
            chunker_spec=chunker_meta.get("spec") or row.get("spec") or f"fixed:{row['limit']}",
            stride=chunker_meta.get("stride", 0),
            chunker_canonical=chunker_meta.get("canonical"),
            chunker_sha256=chunker_meta.get("sha256", ""),
            splitter_version=chunker_meta.get("splitter_version"),
            fallbacks=chunker_meta.get("fallbacks", {}),
            boundary_shifts=chunker_meta.get("boundary_shifts", 0),
        )
    spec = row.get("spec")
    if spec and spec != f"fixed:{row['limit']}":
        return PlannedChunks(chunks=chunks, max_body_tokens=row["limit"], chunker_spec=spec)
    return _ref.ChunkPlan(chunks, row["limit"])


def _mint_cached(
    run_dir: Path, alias: str, spec: ModelSpec, args: Namespace, directory: Path, reductions: list[Reduction],
    output: dict[str, Any], *, chunker_prefix: str | None = None, chunker: Chunker | None = None,
) -> None:
    """Reduce one chunk cache into new outputs and move them into the run.

    The outputs are written to a temporary directory inside the run and then
    moved to ``cards/<alias>/<key>`` and ``vectors/<alias>/<key>``. Each
    moved directory gets a ``.reduction-sha256`` marker; an existing target
    is only replaced if its marker names the same reduction. Documents
    without chunks get an unembedded card (for models with a card profile).

    Args:
        run_dir: The run directory.
        alias: The model alias.
        spec: The model spec recorded in the run.
        args: The run's recorded mint settings.
        directory: The chunk cache directory.
        reductions: The reductions to compute.
        output: The model's manifest outputs entry; the new reductions are
            added to it and its card count increased, in place.
        chunker_prefix: The cache's chunker label, or None for the default chunker.
        chunker: The cache's chunker, recorded in the output descriptions.

    Raises:
        ValueError: If a target directory exists and belongs to another reduction.
    """
    matrix = np.load(directory / "chunks.f32.npy", mmap_mode="r", allow_pickle=False)
    producer = Producer(args, "", spec, reductions, Timing("cpu"))
    key_for = lambda red: f"{chunker_prefix}/{red.label}" if chunker_prefix else red.label  # output key
    with tempfile.TemporaryDirectory(prefix=".reduce-", dir=run_dir) as temporary:
        work = Path(temporary)
        with ExitStack() as stack:
            writers = {
                key_for(red): OutputWriter(stack, work, spec, red, args, output_key=key_for(red), chunker=chunker)
                for red in reductions
            }
            source = stack.enter_context((directory / "documents.jsonl").open(encoding="utf-8"))
            for line in source:
                row = json.loads(line)
                prep = restore_template(row["template"])
                for reduction in reductions:
                    if row["count"]:
                        start = row["start"]
                        vectors = matrix[start:start + row["count"]]
                        plan = _plan_from_row(row)
                        spans = [(chunk.token_start, chunk.token_end) for chunk in plan.chunks]
                        vector = reduction.reduce(vectors, row["counts"], spans=spans)
                        item = producer.pack_vector(prep, plan, vector, reduction, preimage_sha=row["template"]["preimage_sha256"])
                    elif spec.profile:
                        card, meta = _ref.pack_and_sign(
                            prep, b"", {"embedding_mode": "none"}, args, signing=producer.signing,
                            include_preimage=args.include_preimage, record_title_source=True,
                        )
                        item = encode_result(card, meta, None)
                    else:
                        continue
                    writers[key_for(reduction)].append(row["doc_id"], item)
        for category in ("cards", "vectors"):
            for reduction in reductions:
                output_key = key_for(reduction)
                generated = work / category / Path(output_key)
                if generated.is_dir():
                    target = run_dir / category / alias / Path(output_key)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    marker = ".reduction-sha256"
                    if target.exists():
                        prior = target / marker
                        if target.is_symlink() or not prior.is_file() or prior.read_text(encoding="utf-8").strip() != reduction.sha256:
                            raise ValueError(f"Existing files do not belong to this reduction: {target}")
                        shutil.rmtree(target)
                    (generated / marker).write_text(reduction.sha256 + "\n", encoding="utf-8")
                    generated.replace(target)
        for label, writer in writers.items():
            description = writer.result()
            output["reductions"][label] = description
            output["cards"] += description["cards"]
