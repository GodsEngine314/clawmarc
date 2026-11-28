"""Command line for minting, benchmarking, and evaluating ClawMARc runs."""

import argparse
import contextlib
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psutil

from .sources import SOURCES, Source, load_source
from .sources.base import DEFAULT_SEED


SOURCE_ARGUMENTS = {"folder": "PATH", "mldr": "LANG", "beir": "PATH_OR_NAME", "msmarco": "passage",
                    "cranfield": "PATH", "oldreuters": "PATH", "newreuters": "PATH"}
PATH_SETTINGS = {"queries", "qrels", "mldr_root", "runs_dir"}
MINT_DEFAULTS = {"title": "", "abstract": "", "keywords": "", "classification": "", "sequence": 1}
BACKENDS = ("mmap", "numpy", "torch", "faiss-flat", "faiss-ivf", "faiss-hnsw")


def _positive(value: str) -> int:
    """argparse type: parse an integer >= 1.

    Args:
        value: The command-line text.

    Returns:
        The integer.

    Raises:
        argparse.ArgumentTypeError: If it is below 1.
        ValueError: If it is not an integer.
    """
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def _nonnegative(value: str) -> int:
    """argparse type: parse an integer >= 0.

    Args:
        value: The command-line text.

    Returns:
        The integer.

    Raises:
        argparse.ArgumentTypeError: If it is negative.
        ValueError: If it is not an integer.
    """
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return number


def _device(value: str) -> str:
    """argparse type: validate a torch device name.

    Args:
        value: The command-line text.

    Returns:
        The value, if it is ``cpu``, ``cuda``, ``cuda:<index>`` or ``mps``.

    Raises:
        argparse.ArgumentTypeError: For anything else.
    """
    if value in {"cpu", "cuda", "mps"} or (value.startswith("cuda:") and value[5:].isdecimal()):
        return value
    raise argparse.ArgumentTypeError("choose cpu, cuda[:INDEX], or mps")


def _mint_options(mint: argparse.ArgumentParser) -> None:
    """Add the mint subcommand's options.

    These cover the source and its options, sampling, models, devices and
    precision, concurrency, chunkers, reductions and output layout, plus the
    reference implementation's own run options (signing, schema, content
    policy, ...) via ``add_run_options``. Card text fields default to
    :data:`MINT_DEFAULTS`.

    Args:
        mint: The ``mint`` subparser, modified in place.
    """
    from ._ref import add_run_options

    mint.add_argument("source", nargs="?", help="Source such as folder:./docs or mldr:en")
    mint.add_argument("--config", type=Path, help="YAML settings or a completed run manifest")
    mint.add_argument("--resume", type=Path, help="Resume a partial or interrupted run")
    mint.add_argument("--sample", default="all", metavar="SPEC", help="all, first:N, random:N, qrels:Q[+D], or ids:FILE")
    mint.add_argument("--seed", default=DEFAULT_SEED, type=int)
    mint.add_argument("--split", help="Query split, or 'none' for a document-only run")
    mint.add_argument("--mode", choices=("corpus", "positives"), help="MLDR corpus or positive passages")
    mint.add_argument("--mldr-root", type=Path, help="Directory containing the MLDR language directories")
    mint.add_argument("--mldr-revision", help="Hugging Face revision for missing local MLDR files")
    mint.add_argument("--glob", help="Recursive folder glob")
    mint.add_argument("--embed-title", action=argparse.BooleanOptionalAction, default=None,
                      help="Cranfield/Reuters: include the title in the embedded text "
                           "(default: yes for cranfield, no for the Reuters sources)")
    mint.add_argument("--topic-min-docs", type=_positive, help="Reuters topics split: smallest topic to use as a query")
    mint.add_argument("--topic-max-docs", type=_positive, help="Reuters topics split: largest topic to use as a query")
    mint.add_argument("--include-hidden", action="store_true")
    mint.add_argument("--queries", type=Path, help="Folder queries.tsv override")
    mint.add_argument("--qrels", type=Path, help="Folder qrels.tsv override")
    mint.add_argument("--models", nargs="+", help="Embedding model aliases or registered local snapshots")
    mint.add_argument("--model-revision", help="Hugging Face commit for the selected model")
    mint.add_argument("--allow-remote-code", action="store_true", help="Allow the pinned jina-v3 adapter code")
    device = mint.add_mutually_exclusive_group()
    device.add_argument("--device", type=_device, help="Default: cuda, then mps, then cpu, whichever is available")
    device.add_argument("--devices", nargs="+", type=_device, help="One embedding device per process")
    mint.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto",
                      help="Encoder precision; auto uses fp16 on CUDA for models checked against fp32, else fp32")
    mint.add_argument("--direct-ids", action=argparse.BooleanOptionalAction, default=True,
                      help="Feed planned token ids to the encoder instead of re-tokenizing decoded chunk text")
    mint.add_argument("--sign-procs", type=_nonnegative, default=0,
                      help="Sign cards in N worker processes; 0 signs in this process")
    mint.add_argument("--host-label", help="Human-readable host label for the run manifest")
    mint.add_argument("--runs-dir", type=Path, default=Path("runs"))
    mint.add_argument("--layout", choices=("shards", "files"), default="shards")
    mint.add_argument("--shard-size", type=_positive, default=100_000)
    mint.add_argument("--record-docs", action=argparse.BooleanOptionalAction, default=True)
    mint.add_argument("--include-preimage", action="store_true")
    mint.add_argument("--keep-full-text", action="store_true", help="Save extracted text for lexical evaluation")
    mint.add_argument("--keep-checkpoints", action="store_true")
    mint.add_argument("--fail-fast", action="store_true")
    mint.add_argument("--quiet", action="store_true")
    mint.add_argument("--threads", type=_nonnegative, default=1, help="Use 0 for unbatched serial minting")
    mint.add_argument("--prep-workers", type=_positive)
    mint.add_argument("--sign-workers", type=_positive, default=1)
    mint.add_argument("--prep-procs", type=_nonnegative, default=0,
                      help="Prepare and tokenize in N worker processes instead of --prep-workers threads (avoids the GIL)")
    mint.add_argument("--torch-threads", type=_positive)
    mint.add_argument("--batch-chunks", type=_positive, default=64)
    mint.add_argument("--sort-window", type=_positive, default=64)
    mint.add_argument("--max-inflight", type=_positive, default=128)
    mint.add_argument("--text-cache-mb", type=_nonnegative, default=128)
    mint.add_argument("--chunkers", nargs="+",
                      help="Chunker specs such as fixed:480, fixed:480,overlap=64, sent:480, para:480,overlap=1")
    mint.add_argument("--reductions", nargs="+", default=["mean_tokw"])
    mint.add_argument("--keep-chunk-vectors", action="store_true")
    mint.add_argument("--card-dim", type=_positive)
    add_run_options(mint)
    mint.set_defaults(**MINT_DEFAULTS)


def _filter_options(parser: argparse.ArgumentParser) -> None:
    """Add the ``--model``, ``--chunker`` and ``--reduction`` output filters.

    Args:
        parser: A subparser of a command that reads a run, modified in place.
    """
    parser.add_argument("--model")
    parser.add_argument("--chunker")
    parser.add_argument("--reduction")


def _parser() -> tuple[argparse.ArgumentParser, argparse.ArgumentParser]:
    """Build the argument parser.

    Subcommands: ``sources``, ``mint``, ``inspect``, ``verify``, ``bench``,
    ``report``, ``reduce``, ``export`` and ``eval``.

    Returns:
        ``(top-level parser, mint subparser)``; the mint subparser is needed
        separately to validate saved settings and set their defaults.
    """
    parser = argparse.ArgumentParser(prog="mintkit", description=__doc__)
    commands = parser.add_subparsers(dest="subcommand", required=True)
    sources = commands.add_parser("sources", help="List sources or the splits of one source")
    sources.add_argument("source", nargs="?")
    mint = commands.add_parser("mint", help="Mint and sign a run")
    _mint_options(mint)
    inspect = commands.add_parser("inspect", help="Show a run manifest or one card")
    inspect.add_argument("run_dir", type=Path)
    inspect.add_argument("--card", type=_nonnegative)
    _filter_options(inspect)
    verify = commands.add_parser("verify", help="Verify available card outputs")
    verify.add_argument("run_dir", type=Path)
    verify.add_argument("--c", action="store_true", help="Also verify with the independent C implementation")
    bench = commands.add_parser("bench", help="Run a minting benchmark preset")
    bench.add_argument("preset")
    bench.add_argument("--folder", type=Path)
    bench.add_argument("--models", nargs="+", default=["bge", "mbert", "mpnet"])
    bench.add_argument("--device", type=_device)
    bench.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    bench.add_argument("--allow-remote-code", action="store_true")
    bench.add_argument("--runs-dir", type=Path, default=Path("runs"))
    bench.add_argument("--repeat", type=_positive, default=3)
    bench.add_argument("--sweep", nargs="+")
    bench.add_argument("--output", type=Path, default=Path("benchmarks/results.csv"))
    commands.add_parser("report", help="Show run or benchmark summaries").add_argument("path", type=Path)
    reduce = commands.add_parser("reduce", help="Mint alternate reductions from cached chunks")
    reduce.add_argument("run_dir", type=Path)
    reduce.add_argument("--reductions", nargs="+", required=True)
    reduce.add_argument("--model")
    reduce.add_argument("--chunker")
    export = commands.add_parser("export", help="Export packed vectors and card header columns")
    export.add_argument("run_dir", type=Path)
    _filter_options(export)
    evaluate = commands.add_parser("eval", help="Measure retrieval agreement, latency, and IR quality")
    evaluate.add_argument("run_dir", type=Path)
    _filter_options(evaluate)
    evaluate.add_argument("--backends", nargs="+", choices=BACKENDS, default=["mmap", "numpy"])
    evaluate.add_argument("--dims", nargs="+")
    evaluate.add_argument("--device", nargs="+", type=_device)
    evaluate.add_argument("--query-device", type=_device)
    evaluate.add_argument("--allow-remote-code", action="store_true")
    evaluate.add_argument("--k", nargs="+", type=_positive, default=[10, 100])
    evaluate.add_argument("--dtype", choices=("float16", "float32"), default="float32")
    evaluate.add_argument("--block-size", type=_positive, default=65_536)
    evaluate.add_argument("--nprobe", nargs="+", type=_positive, default=[1, 4, 16, 64])
    evaluate.add_argument("--ef-search", nargs="+", type=_positive, default=[16, 64, 256])
    evaluate.add_argument("--scale-to", type=_positive)
    evaluate.add_argument("--latency-queries", type=_positive, default=100)
    evaluate.add_argument("--compare-run", type=Path)
    evaluate.add_argument("--lexical", action=argparse.BooleanOptionalAction, default=True)
    evaluate.add_argument("--output", type=Path, default=Path("benchmarks/retrieval.csv"))
    return parser, mint


def _source_for_mint(args: argparse.Namespace) -> Source:
    """Load the source named on the command line, with its source-specific options.

    Also settles ``args.split``: ``none`` becomes None (a document-only run),
    and an unset split becomes the source's preferred evaluation split (MLDR
    ``dev``, MS MARCO ``dev/small``, BEIR and Cranfield ``test``, Reuters
    ``topics``) or else its first split, if it has any.

    Args:
        args: The mint settings; ``args.split`` is updated in place.

    Returns:
        The loaded source.

    Raises:
        ValueError: If options for one kind of source are given for another
            (folder, MLDR, title and Reuters topic options).
    """
    kind = args.source.partition(":")[0]
    folder = {"glob": args.glob, "queries_path": args.queries, "qrels_path": args.qrels}
    mldr = {"mode": args.mode, "root": args.mldr_root, "revision": args.mldr_revision}
    if kind != "folder" and (args.include_hidden or any(value is not None for value in folder.values())):
        raise ValueError("Folder input options apply only to folder sources")
    if kind != "mldr" and any(value is not None for value in mldr.values()):
        raise ValueError("MLDR input options apply only to MLDR sources")
    collection = {"embed_title": args.embed_title}
    topics = {"topic_min_docs": args.topic_min_docs, "topic_max_docs": args.topic_max_docs}
    if kind not in {"cranfield", "oldreuters", "newreuters"} and args.embed_title is not None:
        raise ValueError("--embed-title applies only to the cranfield and Reuters sources")
    if kind not in {"oldreuters", "newreuters"} and any(value is not None for value in topics.values()):
        raise ValueError("Topic options apply only to the Reuters sources")
    chosen = {"folder": folder, "mldr": mldr, "cranfield": collection,
              "oldreuters": collection | topics, "newreuters": collection | topics}.get(kind, {})
    options = {key: value for key, value in chosen.items() if value is not None}
    if kind == "folder":
        options["include_hidden"] = args.include_hidden
    if kind == "mldr":
        options["split"] = args.split if args.split not in {None, "none"} else "dev"
    source = load_source(args.source, **options)
    if args.split == "none":
        args.split = None
    elif args.split is None:
        available = source.splits()
        preferred = {"mldr": "dev", "msmarco": "dev/small", "beir": "test", "cranfield": "test",
                     "oldreuters": "topics", "newreuters": "topics"}.get(kind)
        args.split = preferred if preferred in available else next(iter(available), None)
    return source


def _mint(
    args: argparse.Namespace, invocation: list[str], *, resume_dir: Path | None = None,
    previous: dict[str, Any] | None = None,
) -> Path:
    """Validate the mint settings, resolve models and chunkers, and run the mint.

    Fills in defaults that depend on the machine (device, prepare workers,
    torch threads), resolves the schema and content policy paths, and checks
    the settings against each other: one device per process, ``--max-inflight``
    at least ``--sort-window``, ctxprefix only with plain fixed chunkers,
    ``--card-dim`` compatible with every model, and no model options in a
    ``--no-embed`` run. When replaying or resuming a recorded run, the
    resolved precisions and chunkers must match the recorded ones.

    Args:
        args: The parsed (or replayed) mint settings; updated in place.
        invocation: The command-line arguments, recorded in the manifest.
        resume_dir: The run directory being resumed, or None.
        previous: The resumed run's manifest, or None.

    Returns:
        The run directory.

    Raises:
        ValueError: For invalid or inconsistent settings.
    """
    from . import _ref
    from .chunking import parse_chunkers
    from .models import default_device, resolve_models, resolve_precision
    from .pipeline import run_serial
    from .reductions import parse_reductions

    if not args.source:
        raise ValueError("Mint requires a source")
    if args.devices is not None:
        if len(args.devices) != 1:
            raise ValueError("Mint supports one embedding device per process")
        args.device = args.devices[0]
    if args.device is None:
        args.device = default_device()
    physical = psutil.cpu_count(logical=False) or 1
    args.prep_workers = args.prep_workers or max(1, physical // 2)
    if args.torch_threads is None:
        # Prepare workers mostly wait on I/O for text sources; pass --torch-threads for extraction-heavy runs.
        args.torch_threads = physical
    for name in ("schema", "content_policy"):
        if value := getattr(args, name):
            setattr(args, name, str(Path(value).expanduser().resolve()))
    if args.threads and args.max_inflight < args.sort_window:
        raise ValueError("--max-inflight must be at least --sort-window")
    source = _source_for_mint(args)
    models = {"no-embed": None}
    reductions = parse_reductions(args.reductions)
    chunkers = parse_chunkers(args.chunkers) if getattr(args, "chunkers", None) else None
    args.chunkers = [chunker.spec for chunker in chunkers] if chunkers else None
    if chunkers is not None and any(red.name == "ctxprefix" for red in reductions):
        if any(not chunker.is_plain_fixed for chunker in chunkers):
            raise ValueError("ctxprefix can only be combined with plain fixed chunkers")
    if args.embed:
        models = resolve_models(
            args.models or [_ref.DEFAULT_EMBEDDING_MODEL], allow_remote_code=args.allow_remote_code,
            revision=args.model_revision,
        )
        if args.model_revision and len(models) > 1:
            raise ValueError("--model-revision applies to a single model")
        for spec in models.values():
            if args.card_dim and (args.card_dim > spec.dim or (spec.profile and args.card_dim != spec.dim)):
                raise ValueError(f"--card-dim {args.card_dim} is incompatible with {spec.alias} and its registered format")
    elif args.models or args.card_dim or args.keep_chunk_vectors or chunkers is not None or [red.name for red in reductions] != ["mean_tokw"]:
        raise ValueError("--no-embed cannot be combined with models, chunkers, card dimensions, or embedding reductions")
    args.precisions = {
        alias: resolve_precision(args.precision, args.device, spec) if spec else None for alias, spec in models.items()
    }
    expected = (previous or {}).get("config", {}).get("precisions") or getattr(args, "replayed_precisions", None)
    if previous is not None and expected is None:
        expected = {alias: "fp32" if spec else None for alias, spec in models.items()}  # mintkit v0 runs were fp32
    if expected is not None and any(expected[alias] != value for alias, value in args.precisions.items() if alias in expected):
        raise ValueError(f"Encoder precision {args.precisions} differs from the recorded run {expected}; pass --precision explicitly")
    if previous is not None or getattr(args, "has_replayed_chunkers", False):
        raw_expected = previous.get("config", {}).get("chunkers") if previous is not None else args.replayed_chunkers
        expected_chunkers = [c.spec for c in parse_chunkers(raw_expected)] if raw_expected else None
        if expected_chunkers != args.chunkers:
            raise ValueError(f"Chunkers {args.chunkers} differ from the recorded run {expected_chunkers}")
    return run_serial(
        source, args, models, ["python", "-m", "mintkit", *invocation], reductions,
        chunkers=chunkers, resume_dir=resume_dir, previous=previous,
    )


def _saved_settings(
    mint_parser: argparse.ArgumentParser, config: dict[str, Any], *, manifest: bool, cwd: Path | None = None,
) -> dict[str, Any]:
    """Convert saved settings into mint argument values.

    Each key (dashes or underscores) must be a mint option. Values are
    checked and converted with the option's own type and choices; path
    settings become Paths (made absolute against ``cwd`` if given). For a
    manifest, derived keys such as ``model_specs`` and ``precisions`` are
    skipped, and ``models`` may be the recorded ``{alias: name}`` mapping.

    Args:
        mint_parser: The mint subparser, whose actions define the valid settings.
        config: A YAML settings mapping or a manifest's ``config``.
        manifest: Whether ``config`` comes from a run manifest.
        cwd: The directory relative paths are resolved against, or None to
            leave them relative.

    Returns:
        ``{option dest: value}``, ready for ``argparse.Namespace`` or ``set_defaults``.

    Raises:
        ValueError: For an unknown setting, a list where a scalar is expected
            or vice versa, a non-boolean flag, or an unsupported choice.
    """
    actions = {action.dest: action for action in mint_parser._actions}
    settings = {}
    for raw, value in config.items():
        key = raw.replace("-", "_")
        if key in {"model_specs", "issued_unix", "embedding_model", "precisions", "replayed_precisions",
                   "replayed_chunkers", "has_replayed_chunkers", *MINT_DEFAULTS} and manifest:
            continue
        if key not in actions or key in {"help", "resume", "config"}:
            raise ValueError(f"Unknown mint setting {raw!r}")
        action = actions[key]
        if key in PATH_SETTINGS and value is not None:
            value = Path(value).expanduser()
            if cwd and not value.is_absolute():
                value = cwd / value
        elif value is not None:
            if manifest and key == "models" and isinstance(value, dict):
                value = [model for model in value.values() if model is not None] or None
                if value is None:
                    settings[key] = value
                    continue
            is_list = action.nargs == "+"
            if is_list and not isinstance(value, list):
                raise ValueError(f"Setting {raw!r} requires a list")
            values = value if is_list else [value]
            # BooleanOptionalAction flags such as --embed-title default to None, not to a bool.
            if isinstance(action.default, bool) or isinstance(action, argparse.BooleanOptionalAction):
                if not isinstance(value, bool):
                    raise ValueError(f"Setting {raw!r} expects true or false")
            elif any(isinstance(item, (dict, list)) for item in values):
                raise ValueError(f"Setting {raw!r} requires scalar values")
            else:
                values = [action.type(str(item)) if action.type is not None else str(item) for item in values]
                if action.choices and any(item not in action.choices for item in values):
                    raise ValueError(f"Unsupported value for {raw!r}")
                value = values if is_list else values[0]
        settings[key] = value
    return settings


def _mint_command(
    parser: argparse.ArgumentParser, mint_parser: argparse.ArgumentParser, args: argparse.Namespace,
    invocation: list[str],
) -> Path:
    """Run the mint subcommand in one of its three forms.

    * ``mint --resume RUN_DIR``: reload the recorded settings and continue
      the run from its checkpoints, in the run's original working directory.
    * ``mint --config FILE``: use a YAML settings file, or replay a completed
      run's ``manifest.json``, as defaults that command-line options override.
      A replayed manifest also pins the recorded precisions and chunkers.
    * otherwise: mint with the command-line options.

    Args:
        parser: The top-level parser (to re-parse with saved defaults).
        mint_parser: The mint subparser.
        args: The parsed command line.
        invocation: The raw command-line arguments.

    Returns:
        The run directory.

    Raises:
        ValueError: If ``--resume`` is combined with other arguments, the run
            cannot be resumed, or the config file is invalid.
    """
    from .operations import read_run

    if args.resume:
        rest = invocation[1:]  # after "mint"; the top-level parser has no options of its own
        option, inline, _ = rest[0].partition("=") if rest else ("", "", "")
        alone = len(option) > 2 and "--resume".startswith(option) and len(rest) == (1 if inline else 2)
        if not alone or args.source or args.config:
            raise ValueError("Use mint --resume RUN_DIR by itself")
        directory = args.resume.expanduser().resolve()
        previous = read_run(directory, allow_partial=True)
        if previous["status"] == "complete" or not (directory / ".checkpoints").is_dir():
            raise ValueError("The run has no resumable checkpoint")
        config = _saved_settings(mint_parser, previous["config"], manifest=True)
        config.setdefault("direct_ids", False)
        saved = argparse.Namespace(**(vars(args) | config | MINT_DEFAULTS))
        cwd = Path(previous.get("cwd", "."))
        with contextlib.chdir(cwd):
            return _mint(saved, invocation, resume_dir=directory, previous=previous)
    if args.config:
        import yaml

        path = args.config.expanduser()
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise ValueError("Mint config must be a mapping")
        is_manifest = document.get("schema") == "mintkit-run-1"
        default_cwd = Path(document["cwd"]) if is_manifest and "cwd" in document else Path.cwd()
        if is_manifest:
            try:
                config = document["config"].copy()
                if "source" not in config:
                    config["source"] = document["source"]["spec"]
            except (AttributeError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid run manifest in {path}") from exc
        else:
            config = document
        if not isinstance(config, dict):
            raise ValueError("Mint settings must be a mapping")
        settings = _saved_settings(mint_parser, config, manifest=is_manifest, cwd=default_cwd)
        if is_manifest:
            settings.setdefault("direct_ids", False)  # mintkit v0 re-tokenized decoded chunk text
        mint_parser.set_defaults(**settings)
        replayed = parser.parse_args(invocation)
        # Saved paths are now absolute against the run's cwd; relative paths still left came from this
        # command line and belong to the caller's directory, not to the replayed run's.
        defaults = {action.dest: action.default for action in mint_parser._actions}
        for key in PATH_SETTINGS:
            value = getattr(replayed, key, None)
            if isinstance(value, Path) and value != settings.get(key, defaults.get(key)):
                setattr(replayed, key, Path.cwd() / value.expanduser())  # no-op join for absolute paths
        if is_manifest:
            replayed.replayed_precisions = config.get("precisions") or {
                alias: "fp32" if spec else None for alias, spec in config.get("model_specs", {}).items()
            }
            replayed.replayed_chunkers = config.get("chunkers")
            replayed.has_replayed_chunkers = True
        with contextlib.chdir(default_cwd):
            return _mint(replayed, invocation)
    return _mint(args, invocation)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point: parse the arguments and run the subcommand.

    Expected errors (invalid input, I/O, failed runs, failed subprocesses)
    are printed as ``mintkit: <message>`` and exit with status 1; Ctrl-C
    exits with status 130.

    Args:
        argv: The arguments without the program name; None uses ``sys.argv[1:]``.

    Returns:
        0 on success (errors exit through ``parser.exit``).
    """
    parser, mint_parser = _parser()
    invocation = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(invocation)
    try:
        if args.subcommand == "sources":
            if args.source is None:
                print("\n".join(f"{kind}:{SOURCE_ARGUMENTS.get(kind, 'VALUE')}" for kind in SOURCES))
            else:
                source = load_source(args.source)
                print("\n".join([source.name, *source.splits()]))
        elif args.subcommand == "mint":
            print(_mint_command(parser, mint_parser, args, invocation))
        elif args.subcommand == "inspect":
            from .operations import inspect

            print(json.dumps(inspect(
                args.run_dir.expanduser(), model=args.model, reduction=args.reduction,
                chunker=args.chunker, ordinal=args.card,
            ), indent=2))
        elif args.subcommand == "verify":
            from .operations import verify

            print(f"Verified {verify(args.run_dir.expanduser(), use_c=args.c)} cards")
        elif args.subcommand == "bench":
            from .benchmark import bench
            from .models import default_device

            args.device = args.device or default_device()
            bench(args, parser, _mint)
            print(args.output)
        elif args.subcommand == "report":
            from .benchmark import report

            report(args.path.expanduser())
        elif args.subcommand == "reduce":
            from .reduce_run import reduce_run
            from .reductions import parse_reductions

            reduce_run(args.run_dir.expanduser(), parse_reductions(args.reductions), model=args.model, chunker=args.chunker)
        elif args.subcommand == "export":
            from .retrieve.matrix import export_run

            count = export_run(args.run_dir.expanduser(), model=args.model, reduction=args.reduction, chunker=args.chunker)
            print(f"Exported {count} vectors")
        elif args.subcommand == "eval":
            from .evaluate import evaluate
            from .models import default_device

            args.device = args.device or [default_device()]
            args.query_device = args.query_device or args.device[0]
            args.run_dir = args.run_dir.expanduser()
            if args.compare_run:
                args.compare_run = args.compare_run.expanduser()
            args.dims = [_positive(dim) for value in args.dims for dim in value.split(",")] if args.dims else None
            print(f"Wrote {evaluate(args)} retrieval benchmark rows")
    except (ValueError, OSError, RuntimeError, argparse.ArgumentTypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"mintkit: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "mintkit: interrupted\n")
    return 0
