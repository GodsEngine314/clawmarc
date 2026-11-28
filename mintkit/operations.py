"""Inspect and verify both serial and reduction-aware run layouts."""

import json
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import _ref
from .store import ShardReader, verify_output


def read_run(directory: Path, *, allow_partial: bool = False) -> dict[str, Any]:
    """Load a run's ``manifest.json`` and check its basic shape.

    Args:
        directory: The run directory.
        allow_partial: Also accept runs whose status is not ``complete``
            (running, partial or failed).

    Returns:
        The parsed manifest.

    Raises:
        ValueError: If the manifest lacks ``status``, ``outputs`` or
            ``schema``, is not a ``mintkit-run-1`` manifest, is incomplete
            (without ``allow_partial``), or its outputs are not a mapping.
    """
    try:
        run = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        status = run["status"]
        outputs = run["outputs"]
        schema = run["schema"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid run manifest in {directory}") from exc
    if schema != "mintkit-run-1" or (status != "complete" and not allow_partial):
        raise ValueError(f"Expected a complete mintkit-run-1 manifest in {directory}")
    if not isinstance(outputs, dict):
        raise ValueError(f"Invalid outputs in {directory}")
    return run


def _name(value: str) -> str:
    """Check that a manifest value is a single safe path component.

    Args:
        value: A file or directory name taken from the manifest.

    Returns:
        The value unchanged.

    Raises:
        ValueError: If it is empty, ``.``, ``..`` or contains a path separator.
    """
    if Path(value).name != value or value in {"", ".", ".."}:
        raise ValueError(f"Invalid output path component {value!r}")
    return value


def _variant_path(value: str) -> Path:
    """Turn an output label into a safe relative path.

    Args:
        value: ``<reduction label>`` or ``<chunker label>/<reduction label>``.

    Returns:
        The label as a one- or two-component relative Path.

    Raises:
        ValueError: If it has more than two components or an unsafe one.
    """
    parts = value.split("/")
    if not 1 <= len(parts) <= 2 or any(_name(part) != part for part in parts):
        raise ValueError(f"Invalid output path {value!r}")
    return Path(*parts)


def _matches_chunker(output: dict[str, Any], chunker: str | None) -> bool:
    """Tell whether an output matches a ``--chunker`` filter.

    Args:
        output: One reduction entry of a model's manifest outputs.
        chunker: The filter: a chunker label (``sent480-1a2b3c``), spec
            (``sent:480``) or name (``sent``); or None to match everything.
            Outputs made with the default chunker carry no chunker info and
            match ``default`` or ``fixed``.

    Returns:
        True if the output matches.
    """
    if chunker is None:
        return True
    info = output.get("chunker")
    if info is None:
        return chunker in {"default", "fixed"}
    return chunker in {
        output.get("chunker_label"),
        output.get("chunker_spec"),
        info.get("name"),
    }


def variants(
    directory: Path, run: dict[str, Any], *,
    model: str | None = None, reduction: str | None = None, chunker: str | None = None,
) -> Iterator[tuple[str, str, Path, dict[str, Any]]]:
    """Enumerate a run's outputs, optionally filtered by model, reduction and chunker.

    Legacy outputs (without a ``reductions`` mapping) count as a single
    ``mean_tokw`` output made with the default chunker.

    Args:
        directory: The run directory.
        run: The run manifest, from :func:`read_run`.
        model: Keep only this model alias.
        reduction: Keep only outputs whose full label, reduction label or
            reduction name equals this.
        chunker: Keep only outputs matching this chunker filter (see
            :func:`_matches_chunker`).

    Yields:
        ``(model alias, output label, card directory, output entry)`` tuples.
        The card directory is ``cards/<alias>/<label>``; the output entry is
        the manifest dict describing the output (layout, counts, shards, ...).
    """
    for alias, group in run["outputs"].items():
        if model is not None and alias != model:
            continue
        root = directory / "cards" / _name(alias)
        if "reductions" not in group:
            if (reduction is None or reduction == "mean_tokw") and chunker in {None, "default", "fixed"}:
                yield alias, "mean_tokw", root, group
            continue
        for label, output in group["reductions"].items():
            if not _matches_chunker(output, chunker):
                continue
            red_label = label.split("/")[-1]
            if reduction is None or reduction in {label, red_label, output["reduction"]["name"]}:
                yield alias, label, root / _variant_path(label), output


def iter_cards(directory: Path, output: dict[str, Any]) -> Iterator[bytes]:
    """Read the cards of one output in ordinal order.

    Args:
        directory: The output's card directory.
        output: The output's manifest entry; its ``layout`` is ``shards``
            (cards read from each shard in turn) or ``files`` (one
            ``<ordinal>.cxcc`` file per card). Vector-only outputs yield nothing.

    Yields:
        The raw bytes of each card.
    """
    if output["layout"] == "shards":
        for shard in output["shards"]:
            with ShardReader(directory / _name(shard["path"])) as reader:
                yield from reader
    elif output["layout"] == "files":
        for ordinal in range(output["cards"]):
            yield (directory / f"{ordinal:012d}.cxcc").read_bytes()


def inspect(
    directory: Path, *, model: str | None = None, reduction: str | None = None,
    chunker: str | None = None, ordinal: int | None = None,
) -> dict[str, Any]:
    """Return a run's manifest, or one decoded card.

    Args:
        directory: The run directory (partial runs are accepted).
        model: Restrict the card lookup to this model alias.
        reduction: Restrict the card lookup to this reduction.
        chunker: Restrict the card lookup to this chunker.
        ordinal: The zero-based card ordinal to decode; None returns the manifest.

    Returns:
        The manifest, or the fields of the card at ``ordinal`` in the first
        matching card output that has it, decoded by the reference
        ``unpack_basic`` (which also checks the signature).

    Raises:
        ValueError: If no matching output has a card at that ordinal.
    """
    run = read_run(directory, allow_partial=True)
    if ordinal is None:
        return run
    for _, _, root, output in variants(directory, run, model=model, reduction=reduction, chunker=chunker):
        if output["layout"] == "vectors" or not 0 <= ordinal < output["cards"]:
            continue
        if output["layout"] == "files":
            return _ref.unpack_basic((root / f"{ordinal:012d}.cxcc").read_bytes())
        within_shard = ordinal
        for shard in output["shards"]:
            if within_shard < shard["cards"]:
                with ShardReader(root / _name(shard["path"])) as reader:
                    return _ref.unpack_basic(reader.card(within_shard))
            within_shard -= shard["cards"]
    raise ValueError(f"No card at ordinal {ordinal}")


def verify(directory: Path, *, use_c: bool = False) -> int:
    """Verify every card output of a run.

    Each output is checked by :func:`store.verify_output` (SHA256SUMS,
    signatures, index rows, sidecars, payload digests and vector norms).
    With ``use_c``, every card is also passed through the independent C
    verifier from the reference directory, building it in a temporary
    directory with ``make`` if no prebuilt binary exists.

    Args:
        directory: The run directory (partial runs are accepted).
        use_c: Also run the C verifier on every card.

    Returns:
        The total number of cards verified.

    Raises:
        ValueError: If the run has no card outputs or any check fails.
        subprocess.CalledProcessError: If building the C verifier fails or
            it rejects a card.
    """
    run = read_run(directory, allow_partial=True)
    outputs = [(root, output) for _, _, root, output in variants(directory, run) if output["layout"] != "vectors"]
    if not outputs:
        raise ValueError("Run has no card outputs")
    count = sum(verify_output(root, output) for root, output in outputs)
    if use_c:
        reference = _ref.REFERENCE_DIR / "c"
        tool = reference / "build" / "cxcc-verify"
        with tempfile.TemporaryDirectory(prefix="mintkit-verify-") as temp:
            workspace = Path(temp)
            if not tool.is_file():
                for source in reference.iterdir():
                    if source.is_file():
                        shutil.copy2(source, workspace / source.name)
                subprocess.run(["make", "build/cxcc-verify"], cwd=workspace, check=True)
                tool = workspace / "build" / "cxcc-verify"
            card_path = workspace / "card.cxcc"
            for root, output in outputs:
                for card in iter_cards(root, output):
                    card_path.write_bytes(card)
                    subprocess.run([str(tool), str(card_path)], stdout=subprocess.DEVNULL, check=True)
    return count
