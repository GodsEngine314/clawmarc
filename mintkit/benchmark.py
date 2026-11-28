"""Execute fixed mint presets and record measured runs."""

import argparse
import csv
import itertools
import json
import statistics
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml


BENCH_FIELDS = ("schema", "preset", "model", "device", "host", "cpu", "gpus", "python", "torch",
                "run_ids", "settings", "cards_per_s_median", "cards_per_s_min", "cards_per_s_max",
                "tokens_per_s_median", "latency_p99_s_median", "bottleneck")
SWEEP_FIELDS = {"batch_chunks", "prep_workers", "sign_workers", "sort_window", "max_inflight", "torch_threads",
                "prep_procs", "sign_procs"}
ZERO_SWEEP_FIELDS = {"prep_procs", "sign_procs"}


def append_rows(path: Path, fields: tuple[str, ...], rows: Iterable[Mapping[str, Any]]) -> None:
    """Append rows to a CSV file shared by several runs, under an exclusive lock.

    A new (or empty) file gets the header first. An existing file must have
    exactly ``fields`` as its header, so rows from incompatible schema
    versions are never mixed. Parent directories are created as needed.

    Args:
        path: The CSV file to append to.
        fields: The column names, in order.
        rows: One mapping per row, keyed by the names in ``fields``.

    Raises:
        ValueError: If the file already has a different header.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as stream:
        if sys.platform != "win32":
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        header = next(csv.reader(stream), None)
        if header is not None and tuple(header) != fields:
            raise ValueError(f"Incompatible CSV header in {path}")
        stream.seek(0, 2)
        writer = csv.DictWriter(stream, fieldnames=fields)
        if header is None:
            writer.writeheader()
        writer.writerows(rows)


def _sweep(specs: Iterable[str] | None) -> Iterator[dict[str, int]]:
    """Expand ``--sweep`` specs into every combination of their values.

    For example ``["batch_chunks=32,64", "prep_workers=2,4"]`` yields four
    dicts, from ``{"batch_chunks": 32, "prep_workers": 2}`` to
    ``{"batch_chunks": 64, "prep_workers": 4}``. With no specs, a single
    empty dict is yielded (one run with the preset's settings).

    Args:
        specs: ``NAME=A,B,...`` strings; NAME is one of :data:`SWEEP_FIELDS`
            (dashes are accepted for underscores) and the values are positive
            integers, or non-negative for :data:`ZERO_SWEEP_FIELDS` (0
            worker processes is the in-process baseline).

    Yields:
        One ``{setting name: value}`` dict per point of the cartesian product.

    Raises:
        ValueError: For an unknown or repeated name, a missing ``=`` or a
            value below the field's minimum.
    """
    settings = {}
    for spec in specs or ():
        name, separator, raw = spec.partition("=")
        name = name.replace("-", "_")
        if not separator or name not in SWEEP_FIELDS or name in settings:
            raise ValueError(f"Invalid benchmark sweep {spec!r}")
        values = [int(value) for value in raw.split(",")]
        floor = 0 if name in ZERO_SWEEP_FIELDS else 1  # 0 worker processes is the in-process baseline
        if any(value < floor for value in values):
            raise ValueError(f"Benchmark sweep values must be at least {floor} in {spec!r}")
        settings[name] = values
    for combination in itertools.product(*settings.values()):
        yield dict(zip(settings, combination, strict=True))


def bench(
    args: argparse.Namespace,
    mint_parser: argparse.ArgumentParser,
    mint: Callable[[argparse.Namespace, list[str]], Path],
) -> None:
    """Run a benchmark preset and append one summary row per model and sweep point.

    The preset (from ``bench_presets.yaml``) supplies a source and mint
    options. For every sweep point, mint is invoked ``args.repeat + 1``
    times; the first run is a warm-up and is discarded. From the remaining
    runs' ``timing.json`` and ``manifest.json`` each model gets a row with the
    median, minimum and maximum documents per second, median tokens per
    second, median p99 latency and the most common bottleneck stage.

    Args:
        args: Parsed ``bench`` arguments: ``preset``, ``folder`` (for presets
            without a source), ``runs_dir``, ``device``, ``precision``,
            ``models``, ``allow_remote_code``, ``sweep``, ``repeat`` and
            ``output`` (the CSV to append to).
        mint_parser: The top-level parser, used to parse each generated
            ``mint ...`` command line.
        mint: The function that performs one mint and returns its run
            directory (``cli._mint``).

    Raises:
        ValueError: For an unknown preset, a preset that needs ``--folder``
            without one, or an invalid sweep.
    """
    presets = yaml.safe_load(Path(__file__).with_name("bench_presets.yaml").read_text(encoding="utf-8"))
    if args.preset not in presets:
        raise ValueError(f"Unknown benchmark preset {args.preset!r}")
    defaults = presets[args.preset].copy()
    source = defaults.pop("source", None) or (f"folder:{args.folder}" if args.folder else None)
    if source is None:
        raise ValueError("folder-pdf requires --folder")
    template = ["mint", source, "--runs-dir", str(args.runs_dir), "--device", args.device, "--precision", args.precision,
                "--models", *args.models, "--quiet"]
    for name, value in defaults.items():
        template.extend((f"--{name}", str(value)))
    if getattr(args, "allow_remote_code", False):
        template.append("--allow-remote-code")
    for settings in _sweep(args.sweep):
        invocation = template.copy()
        for name, value in settings.items():
            invocation.extend((f"--{name.replace('_', '-')}", str(value)))
        samples = []
        for index in range(args.repeat + 1):
            directory = mint(mint_parser.parse_args(invocation), invocation)
            if index > 0:
                timing = json.loads((directory / "timing.json").read_text(encoding="utf-8"))
                manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
                samples.append((manifest, timing))
        machine = samples[0][0]["machine"]
        versions = samples[0][0]["software"]
        rows = []
        for alias in samples[0][1]:
            timings = [timing[alias] for _, timing in samples]
            rates = [timing["cards_per_s"] for timing in timings]
            latencies = [timing["latency_s"]["p99"] for timing in timings if timing["latency_s"]]
            rows.append(dict(
                schema="mintkit-bench-1", preset=args.preset, model=alias, device=args.device,
                host=machine["host_label"], cpu=machine["cpu"], gpus=json.dumps(machine["gpus"]),
                python=versions["python"], torch=versions.get("torch", ""),
                run_ids=" ".join(manifest["run_id"] for manifest, _ in samples), settings=json.dumps(settings, sort_keys=True),
                cards_per_s_median=statistics.median(rates), cards_per_s_min=min(rates), cards_per_s_max=max(rates),
                tokens_per_s_median=statistics.median(timing["tokens_per_s"] for timing in timings),
                latency_p99_s_median=statistics.median(latencies) if latencies else "",
                bottleneck=statistics.mode(timing["bottleneck"] for timing in timings),
            ))
        append_rows(args.output, BENCH_FIELDS, rows)


def report(path: Path) -> None:
    """Print a compact, tab-separated summary of a runs index or benchmark CSV.

    Only the columns among ``run_id``, ``preset``, ``model``, ``device``,
    ``host``, ``source``, ``cards``, ``status``, ``cards_per_s_median`` and
    ``bottleneck`` that the file actually has are printed.

    Args:
        path: A runs directory (its ``INDEX.tsv`` is read), a ``.tsv`` index
            or a benchmark ``.csv``.
    """
    if path.is_dir():
        path = path / "INDEX.tsv"
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t" if path.suffix == ".tsv" else ",")
        fields = [key for key in ("run_id", "preset", "model", "device", "host", "source", "cards",
                                  "status", "cards_per_s_median", "bottleneck") if key in (reader.fieldnames or [])]
        print("\t".join(fields))
        for row in reader:
            print("\t".join(row[key] for key in fields))
