"""Run ordered prepare, embedding, signing, and checkpoint stages.

A model pass reads the selected documents in windows of ``--sort-window``
documents. Each window is prepared, chunk-planned, embedded, signed and then
committed to the checkpoint journal as a unit, so a resumed run re-embeds
exactly the same batches. With ``--threads`` the stages of neighbouring
windows overlap: window N+1 is planned while N is embedded, and N is signed
while N+1 is embedded. When every window is committed, the outputs are rebuilt
from the journal and moved into the run directory.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import signal
import sys
import tempfile
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from . import _ref, manifest
from .artifacts import CacheWriter, OutputWriter, tsv
from .checkpoint import Journal, exclusive_run, window_identity
from .operations import read_run
from .produce import Producer, TextCache, _settled, failure, prepared_template, restore_template
from .reductions import parse_reductions
from .sources._io import sha256_file
from .sources.base import select
from .sources.folder import FolderSource
from .timing import Timing

if TYPE_CHECKING:
    from .chunking import Chunker
    from .models import ModelSpec
    from .produce import Planned
    from .reductions import Reduction
    from .sources.base import Doc, Selection, Source

# _prepare's result: (Prepared or None, failure record or None, perf_counter start time).
PrepareResult = tuple["_ref.Prepared | None", "dict[str, str] | None", float]
# A window staged for embedding: (documents, prepare results, chunk-planning futures).
Staged = tuple["list[Doc]", "list[PrepareResult]", "Planned"]


def _write_retrieval_inputs(run_dir: Path, selection: Selection, minted: set[str]) -> int:
    """Write the run's evaluation inputs, restricted to the documents actually minted.

    ``queries.jsonl`` gets one ``{"qid", "text"}`` line per query that still
    has a positive judgment among the minted documents, and ``qrels.tsv``
    (``qid, doc_id, relevance``) the judgments of those queries. Nothing is
    written for a selection without queries or judgments.

    Args:
        run_dir: The run directory.
        selection: The run's selection, with all queries and judgments.
        minted: The judged documents that got at least one output.

    Returns:
        The number of queries dropped because none of their relevant
        documents was minted.
    """
    if not (selection.queries or selection.qrels):
        return 0
    restricted = selection.restrict_qrels(minted)
    queries = [q for q in selection.queries if any(g > 0 for g in restricted.get(q.qid, {}).values())]
    with (
        (run_dir / "queries.jsonl").open("w", encoding="utf-8") as stream,
        (run_dir / "qrels.tsv").open("w", encoding="utf-8", newline="") as judgments,
    ):
        writer = tsv(judgments)
        writer.writerow(("qid", "doc_id", "relevance"))
        for query in queries:
            stream.write(json.dumps({"qid": query.qid, "text": query.text}, ensure_ascii=False) + "\n")
            for doc_id, grade in restricted[query.qid].items():
                writer.writerow((query.qid, doc_id, grade))
    return len(selection.queries) - len(queries)


def _prepare(producer: Producer, doc: Doc) -> PrepareResult:
    """Prepare one document, catching any error.

    Args:
        producer: The model pass's producer.
        doc: The document.

    Returns:
        ``(prep, None, started)`` on success, or ``(None, failure record,
        started)`` if preparation raised (stage ``extract`` for extraction
        errors, ``prepare`` otherwise). ``started`` is the ``perf_counter``
        time at which work on the document began, for latency.
    """
    started = time.perf_counter()
    try:
        with producer.timing.measure("prepare"):
            prep = producer.prepare(doc)
        return prep, None, started
    except Exception as exc:
        stage = "extract" if isinstance(exc, _ref.ExtractionError) else "prepare"
        return None, failure(doc.doc_id, producer.spec.alias if producer.spec else "no-embed", stage, exc), started


def _prepared_windows(
    selected: Selection, journal: Journal, producer: Producer, executor: Executor | None,
    planner: Executor | None = None,
) -> Iterator[tuple[str, list[Doc], list[Future]]]:
    """Read the selection in windows and submit their prepare jobs ahead of time.

    Up to ``--max-inflight`` documents' worth of windows are read and
    submitted ahead of the one being yielded. Windows already in the journal
    (on resume) are only read to check that their identity is unchanged and
    are not yielded again.

    Args:
        selected: The documents to mint.
        journal: The model's checkpoint journal.
        producer: The model pass's producer (settings and timing).
        executor: A thread pool to prepare in, or None to prepare later in
            the calling thread.
        planner: A process pool that prepares and plans in one task
            (``--prep-procs``); it takes precedence over ``executor``.

    Yields:
        ``(identity, documents, jobs)`` for each new window. ``jobs`` holds
        one Future per document (empty without a pool); thread-pool futures
        resolve to a :func:`_prepare` result, process-pool futures to a
        :func:`_prepare_and_plan` result.

    Raises:
        ValueError: If a resumed window's documents changed, or the source
            now ends before the last checkpointed window.
    """
    args = producer.args
    size = args.sort_window
    ahead = max(1, args.max_inflight // size) if executor or planner else 1
    docs = iter(selected.iter_docs())
    pending = deque()
    resumed = len(journal.windows)
    index = 0
    while True:
        while len(pending) < ahead:
            with producer.timing.measure("read"):
                batch = list(islice(docs, size))
            if not batch:
                break
            identity = window_identity(batch)
            if index < resumed:
                if journal.identity(index) != identity:
                    raise ValueError(f"Source changed in checkpoint window {index}")
            else:
                if planner is not None:
                    jobs = [planner.submit(_prepare_and_plan, doc) for doc in batch]
                else:
                    jobs = [executor.submit(_prepare, producer, doc) for doc in batch] if executor else []
                pending.append((identity, batch, jobs))
            index += 1
        if not pending:
            if index < resumed:
                raise ValueError("Source now ends before the last checkpoint")
            return
        producer.timing.depths = {"prepared_windows": len(pending), "prepare_documents": len(pending) * size}
        identity, batch, jobs = pending.popleft()
        yield identity, batch, jobs


# Per-process producers of the planning and signing worker pools, set by the pool initialisers.
_SIGNER: Producer | None = None
_PLANNER: Producer | None = None


def _start_planner(
    args: argparse.Namespace, source_name: str, spec: ModelSpec, tokenizer: Any, max_seq_length: int,
    chunkers: Sequence[Chunker] | None, default_limit: int | None,
) -> None:
    """Initialise a planning worker process (``--prep-procs``).

    The worker gets a Producer whose ``model`` is a stand-in holding only the
    parent's tokenizer and maximum sequence length, so preparing and chunk
    planning run outside the parent's GIL without loading the model. Ctrl-C
    is ignored here and handled by the parent.

    Args:
        args: The mint settings.
        source_name: The source's name.
        spec: The model.
        tokenizer: The parent model's tokenizer (pickled into the worker).
        max_seq_length: The parent model's maximum sequence length.
        chunkers: The run's chunkers, or None.
        default_limit: The model's default body token limit.
    """
    global _PLANNER
    from types import SimpleNamespace

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _PLANNER = Producer(
        args, source_name, spec, parse_reductions(args.reductions), Timing("cpu"),
        chunkers=chunkers, default_limit=default_limit,
    )
    _PLANNER.model = SimpleNamespace(tokenizer=tokenizer, max_seq_length=max_seq_length)
    _PLANNER.direct = True if _PLANNER.uses_direct_ids() else None  # only selects skip_decode here


def _portable(exc: BaseException) -> RuntimeError:
    """Convert an exception so it can cross the process boundary.

    Args:
        exc: The exception raised in a worker.

    Returns:
        A RuntimeError whose message holds the original type, message and traceback.
    """
    import traceback

    return RuntimeError(f"{type(exc).__name__}: {exc}\n{''.join(traceback.format_exception(exc))}")


def _prepare_and_plan(
    doc: Doc,
) -> tuple[_ref.Prepared | None, dict[str, str] | None, float, dict[str, Any], float, float]:
    """Worker-process task: prepare one document and plan its chunks for every chunking group.

    Args:
        doc: The document.

    Returns:
        ``(prep, failure, started, plans, prepare seconds, chunk seconds)``.
        ``plans`` maps each group label to ``(plan, encoder inputs)`` or to a
        :func:`_portable` error; it is empty if preparation failed or the
        document wants no vector.
    """
    producer = _PLANNER
    prep, error, started = _prepare(producer, doc)
    prepared = time.perf_counter()
    plans = {}
    if error is None and prep.wants_vector:
        for label, (chunker, reductions) in producer.groups.items():
            try:
                plans[label] = producer._plan(prep, reductions[0], chunker)
            except Exception as exc:
                plans[label] = _portable(exc)
    return prep, error, started, plans, prepared - started, time.perf_counter() - prepared


def _start_signer(
    args: argparse.Namespace, source_name: str, spec: ModelSpec | None,
    chunkers: Sequence[Chunker] | None, default_limit: int | None,
) -> None:
    """Initialise a signing worker process (``--sign-procs``).

    Builds one Producer, with its own signing context, per worker; Ctrl-C is
    ignored here and handled by the parent.

    Args:
        args: The mint settings (including the signing key options).
        source_name: The source's name.
        spec: The model, or None for a no-embed run.
        chunkers: The run's chunkers, or None.
        default_limit: The model's default body token limit, so output keys
            match the parent's.
    """
    global _SIGNER
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _SIGNER = Producer(
        args, source_name, spec, parse_reductions(args.reductions), None,
        chunkers=chunkers, default_limit=default_limit,
    )


def _sign_in_worker(
    template: dict[str, Any], groups: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Worker-process task: pack and sign one document's cards from its template.

    Args:
        template: The document's Prepared template, with its preimage.
        groups: The document's chunk vectors, ``{group label: (plan, vectors)}``.

    Returns:
        ``(results, caches, seconds)``: the output of
        :meth:`Producer.pack_all` and the time it took.
    """
    started = time.perf_counter()
    results, caches = _SIGNER.pack_all(restore_template(template), groups)
    return results, caches, time.perf_counter() - started


def _stage_window(
    producer: Producer, batch: list[Doc], jobs: list[Future], prep_pool: Executor | None,
) -> Staged:
    """Wait for a window's documents to be prepared and start their chunk planning.

    Planning is submitted but not waited for, so it overlaps the embedding
    of the previous window. Results from planning worker processes (which
    have six fields) are already planned; their worker times are added to
    the ``prepare`` and ``chunk`` stages.

    Args:
        producer: The model pass's producer.
        batch: The window's documents.
        jobs: Their prepare futures, or empty to prepare them here.
        prep_pool: The thread pool to plan on, or None.

    Returns:
        ``(batch, prepare results, planning futures)``, the input of :func:`_embed_and_sign`.
    """
    ready = [job.result() for job in jobs] if jobs else [_prepare(producer, doc) for doc in batch]
    plans = None
    if ready and len(ready[0]) == 6:  # prepared and planned in worker processes
        plans = {}
        for index, (_, _, _, planned, prepare_s, chunk_s) in enumerate(ready):
            plans[index] = planned
            producer.timing.add("prepare", prepare_s)
            producer.timing.add("chunk", chunk_s)
        ready = [item[:3] for item in ready]
    prepared = {index: prep for index, (prep, error, _) in enumerate(ready) if error is None}
    return batch, ready, producer.plan_window(prepared, prep_pool, plans)


def _embed_and_sign(
    producer: Producer, staged: Staged, sign_pool: Executor | None, procs: int,
) -> Callable[[], list[tuple[dict[str, Any], float]]]:
    """Embed one planned window and hand its documents to the signers.

    Embedding happens now; signing is submitted to the pool (or done right
    away without one). The returned function waits for signing and builds
    the journal rows, so the caller can embed the next window first.

    Args:
        producer: The model pass's producer.
        staged: The window from :func:`_stage_window`.
        sign_pool: A thread or process pool for signing, or None to sign
            in this thread.
        procs: The number of signing processes; non-zero means ``sign_pool``
            is a process pool and documents are sent as templates.

    Returns:
        A function returning ``(journal row, start time)`` per document, in
        window order. A row holds ``doc_id`` and either ``failure`` or
        ``results`` with ``object_sha256``, the template and chunk caches
        (with ``--keep-chunk-vectors``), ``full_text`` (with
        ``--keep-full-text``, where the content policy allows) and token and
        chunk counts.
    """
    batch, ready, planned = staged
    vectors, errors = producer.embed_window(planned)
    alias = producer.spec.alias if producer.spec else "no-embed"
    args = producer.args

    def describe(index: int, doc: Doc) -> PrepareResult:
        """Return a document's prep and its prepare or embed failure."""
        prep, error, started = ready[index]
        if error is None and index in errors:
            error = failure(doc.doc_id, alias, "embed", errors[index][1])
        return prep, error, started

    def finish(
        index: int, doc: Doc, prep: _ref.Prepared | None, error: dict[str, str] | None,
        signed: Callable[[], tuple[dict[str, Any], dict[str, Any]]],
    ) -> dict[str, Any]:
        """Build the journal row for one document from its signed results, or its failure."""
        row = {"doc_id": doc.doc_id}
        if error is None:
            try:
                row["results"], caches = signed()
                row["object_sha256"] = prep.object_sha256.hex()
                if args.keep_chunk_vectors:
                    row["template"] = prepared_template(prep, include_preimage=args.include_preimage)
                    row["caches"] = caches
                allowance = prep.content_policy.get("max_text_prefix_chars", 0) or 0
                if args.keep_full_text and prep.content_policy.get("allow_text_prefix") and (
                    prep.content_policy["name"] == "public_library_science" or len(prep.extracted_text) <= int(allowance)
                ):
                    row["full_text"] = prep.extracted_text
                if index in vectors:
                    plans = [plan for plan, _ in vectors[index].values()]
                    row["tokens"] = sum(sum(plan.token_counts) for plan in plans)
                    row["chunks"] = sum(len(plan.chunks) for plan in plans)
            except Exception as exc:
                error = failure(doc.doc_id, alias, "pack_sign", exc)
        if error is not None:
            row = {"doc_id": doc.doc_id, "failure": error}
        return row

    def pack_here(prep: _ref.Prepared, groups: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Pack and sign in this process, timing the stage."""
        with producer.timing.measure("pack_sign"):
            return producer.pack_all(prep, groups)

    pending = []
    for index, doc in enumerate(batch):
        prep, error, started = describe(index, doc)
        groups = vectors.get(index, {})
        if error is not None:
            job = None
        elif procs:
            job = sign_pool.submit(_sign_in_worker, prepared_template(prep, include_preimage=True), groups)
        elif sign_pool is not None:
            job = sign_pool.submit(pack_here, prep, groups)
        else:
            job = _settled(pack_here, prep, groups)
        pending.append((index, doc, prep, error, started, job))

    def collect() -> list[tuple[dict[str, Any], float]]:
        """Wait for signing in order and return (row, start time) pairs."""
        completed = []
        for index, doc, prep, error, started, job in pending:
            def signed(job: Future | None = job) -> tuple[dict[str, Any], dict[str, Any]]:
                """Return this document's signed results and caches, adding worker signing time."""
                if not procs:
                    return job.result()
                results, caches, seconds = job.result()
                producer.timing.add("pack_sign", seconds)
                return results, caches
            completed.append((finish(index, doc, prep, error, signed), started))
        return completed

    return collect


def _publish(
    run_dir: Path, alias: str, spec: ModelSpec | None,
    variants: list[tuple[Chunker | None, Reduction, str, str]], args: argparse.Namespace,
    journal: Journal, *, first: bool, judged_ids: set[str],
) -> tuple[dict[str, Any], set[str]]:
    """Rebuild a model's outputs from its journal and move them into the run.

    Everything is written to a temporary directory inside the run first:
    the card and vector outputs of every variant, the chunk caches (with
    ``--keep-chunk-vectors``), ``docs.tsv`` (for the first model, with
    ``--record-docs``) and the full text (with ``--keep-full-text``). Then
    each category replaces the model's previous ``cards/``, ``vectors/`` and
    ``chunks/`` directories; they are reproducible from the journal.

    Args:
        run_dir: The run directory.
        alias: The model alias (``no-embed`` for runs without a model).
        spec: The model, or None.
        variants: The producer's variants, ``(chunker, reduction, cache key, output key)``.
        args: The mint settings.
        journal: The model's journal, re-opened to see every committed window.
        first: Whether this is the run's first model (it writes ``docs.tsv``).
        judged_ids: The ids of documents that have judgments.

    Returns:
        ``(output entry, minted)``: the model's manifest outputs entry
        (``model``, ``profile``, total ``cards``, ``documents``, ``failed``
        and a ``reductions`` entry per output key), and the judged documents
        that got at least one output.
    """
    minted = set()
    failed = documents = 0
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=run_dir) as path:
        work = Path(path)
        with ExitStack() as stack:
            writers = {
                output_key: OutputWriter(
                    stack, work, spec, red, args, output_key=output_key,
                    chunker=(None if output_key == red.label else chunker),
                )
                for chunker, red, _, output_key in variants
            }
            caches = {}
            if args.keep_chunk_vectors and spec is not None:
                for key in dict.fromkeys(cache_key for _, _, cache_key, _ in variants):
                    caches[key] = CacheWriter(stack, work / "chunks" / Path(key), spec.dim)
            docs = None
            if first and args.record_docs:
                docs = tsv(stack.enter_context((work / "docs.tsv").open("w", encoding="utf-8", newline="")))
                docs.writerow(("doc_id", "object_sha256"))
            text = None
            if args.keep_full_text:
                text = stack.enter_context((work / "full_text.jsonl").open("w", encoding="utf-8"))
            for sequence, row in enumerate(journal.rows()):
                doc_id = row["doc_id"]
                if "failure" in row:
                    failed += 1
                    continue
                results = row["results"]
                for label, item in results.items():
                    writers[label].append(doc_id, item)
                for key, cache in caches.items():
                    cache.append(sequence, doc_id, row["template"], row["caches"].get(key))
                documents += bool(results)
                if results and doc_id in judged_ids:
                    minted.add(doc_id)
                if docs is not None and results:
                    primary = next(iter(results.values()))
                    docs.writerow((doc_id, primary.get("meta", {}).get("artifact", {}).get("sha256", row.get("object_sha256", ""))))
                if text is not None and "full_text" in row and results:
                    text.write(json.dumps({"doc_id": doc_id, "text": row["full_text"]}, ensure_ascii=False) + "\n")
        for category in ("cards", "vectors", "chunks"):
            if (work / category).is_dir():
                target = run_dir / category / alias
                target.parent.mkdir(exist_ok=True)
                if target.exists():
                    shutil.rmtree(target)  # Outputs are reproducible from the committed journal.
                (work / category).replace(target)
        if (work / "docs.tsv").is_file():
            (work / "docs.tsv").replace(run_dir / "docs.tsv")
        if (work / "full_text.jsonl").is_file():
            (run_dir / "text").mkdir(exist_ok=True)
            (work / "full_text.jsonl").replace(run_dir / "text" / f"{alias}.jsonl")
        progress = {label: writer.result() for label, writer in writers.items()}
    return {
        "model": spec.name if spec else None, "profile": spec.profile if spec else 0,
        "cards": sum(item["cards"] for item in progress.values()), "documents": documents,
        "failed": failed, "reductions": progress,
    }, minted


def _mint_model(
    run_dir: Path, run: dict[str, Any], selected: Selection, alias: str, spec: ModelSpec | None,
    reductions: list[Reduction], chunkers: list[Chunker] | None, args: argparse.Namespace, source: Source,
    failures: TextIO, first: bool, judged_ids: set[str], timing_data: dict[str, Any],
    text_cache: TextCache | None,
) -> tuple[set[str], BaseException | None]:
    """Mint every window for one model (prepare, plan, embed, sign, checkpoint), then publish its outputs.

    Sets up the worker pools for the configured concurrency (prepare
    threads or processes, signing threads or processes), runs the window
    pipeline, and commits each window to the journal. Errors and Ctrl-C stop
    the pass, but whatever was committed is still published, so the run can
    be inspected or resumed. Failures from resumed windows are logged again.

    Args:
        run_dir: The run directory.
        run: The run manifest; ``run["outputs"][alias]`` is set on publish.
        selected: The documents to mint.
        alias: The model alias, or ``no-embed``.
        spec: The model, or None.
        reductions: The reductions to produce.
        chunkers: The run's chunkers, or None.
        args: The mint settings.
        source: The source (for its name).
        failures: The open ``failures.jsonl`` stream.
        first: Whether this is the run's first model.
        judged_ids: The ids of documents that have judgments.
        timing_data: The run's timing summary; ``timing_data[alias]`` is set.
        text_cache: The prepared-document cache shared between models, or None.

    Returns:
        ``(minted, error)``: the judged documents that got an output, and the
        exception that stopped the pass (None if it completed). The error is
        returned rather than raised so the caller can save the manifest first.
    """
    journal = Journal(run_dir / ".checkpoints" / alias)
    def log_failures(rows: Iterator[dict[str, Any]] | list[dict[str, Any]]) -> None:
        """Append the failures among rows to failures.jsonl."""
        for row in rows:
            if "failure" in row:
                failures.write(json.dumps(row["failure"], ensure_ascii=False) + "\n")
        failures.flush()

    if journal.windows:
        log_failures(journal.rows())
    error = None
    timing = Timing(args.device if spec else "cpu")
    new_cards = tokens = chunks = 0
    producer = None
    minted = set()
    with timing:
        try:
            producer = Producer(args, source.name, spec, reductions, timing, text_cache, chunkers=chunkers)
            procs = getattr(args, "sign_procs", 0) if args.threads else 0
            with ExitStack() as stack:
                prep_pool = stack.enter_context(ThreadPoolExecutor(args.prep_workers)) if args.threads else None
                planner = None
                if spec is not None and (chunkers is not None or (args.threads and getattr(args, "prep_procs", 0))):
                    producer._load()
                if args.threads and getattr(args, "prep_procs", 0) and spec is not None:
                    planner = stack.enter_context(ProcessPoolExecutor(
                        args.prep_procs, mp_context=multiprocessing.get_context("spawn"), initializer=_start_planner,
                        initargs=(
                            args, source.name, spec, producer.model.tokenizer, producer.model.max_seq_length,
                            chunkers, producer.default_limit,
                        ),
                    ))
                if procs:
                    sign_pool = stack.enter_context(ProcessPoolExecutor(
                        procs, mp_context=multiprocessing.get_context("spawn"),
                        initializer=_start_signer, initargs=(args, source.name, spec, chunkers, producer.default_limit),
                    ))
                else:
                    sign_pool = stack.enter_context(ThreadPoolExecutor(args.sign_workers)) if args.threads and args.sign_workers > 1 else None
                ahead = 1 if args.threads else 0
                planned, signing = deque(), deque()

                def windows() -> Iterator[tuple[str, Callable[[], list[tuple[dict[str, Any], float]]]]]:
                    """Pipeline windows so that planning, embedding and signing of neighbouring windows overlap."""
                    # Window N+1 is planned while window N is on the encoder, and signed while N+2 is embedded.
                    for identity, batch, jobs in _prepared_windows(selected, journal, producer, prep_pool, planner):
                        planned.append((identity, _stage_window(producer, batch, jobs, prep_pool)))
                        while len(planned) > ahead:
                            identity, staged = planned.popleft()
                            signing.append((identity, _embed_and_sign(producer, staged, sign_pool, procs)))
                            while len(signing) > ahead:
                                yield signing.popleft()
                    while planned:
                        identity, staged = planned.popleft()
                        signing.append((identity, _embed_and_sign(producer, staged, sign_pool, procs)))
                    yield from signing

                for identity, collect in windows():
                    completed = collect()
                    rows = [row for row, _ in completed]
                    with timing.measure("write", len(rows)):
                        journal.commit(identity, rows)
                        log_failures(rows)
                    new_cards += sum(bool(row.get("results")) for row in rows)
                    tokens += sum(row.get("tokens", 0) for row in rows)
                    chunks += sum(row.get("chunks", 0) for row in rows)
                    timing.record_latency(time.perf_counter() - started for _, started in completed)
                    if not args.quiet and len(journal.windows) % 10 == 0:
                        print(f"\r{alias}: {len(journal.windows)} windows, {new_cards} documents this session", end="", file=sys.stderr, flush=True)
                    if args.fail_fast and (failed := next((row["failure"] for row in rows if "failure" in row), None)):
                        raise RuntimeError(f"{failed['doc_id']}: {failed['error']}")
        except (Exception, KeyboardInterrupt) as exc:
            error = exc
        # Without a producer (its construction failed) nothing was minted this session and the output
        # variants are unknown; the journal is left as it is for --resume.
        if producer is not None:
            with timing.measure("flush"):
                journal = Journal(journal.directory)
                output, minted = _publish(
                    run_dir, alias, spec, producer.variants, args, journal, first=first, judged_ids=judged_ids,
                )
            run["outputs"][alias] = output
    timing_data[alias] = timing.result(
        new_cards, {"read": 1, "prepare": (getattr(args, "prep_procs", 0) or args.prep_workers) if args.threads else 1,
                    "chunk": (getattr(args, "prep_procs", 0) or args.prep_workers) if args.threads else 1, "embed": 1,
                    "pack_sign": (getattr(args, "sign_procs", 0) or args.sign_workers) if args.threads else 1, "write": 1},
        tokens, chunks,
    )
    if not args.quiet:
        result = timing_data[alias]
        print(f"\r{alias}: {new_cards} documents, {result['cards_per_s']:.2f} documents/s, bottleneck {result['bottleneck']}", file=sys.stderr)
    return minted, error


def run_serial(
    source: Source, args: argparse.Namespace, models: Mapping[str, ModelSpec | None], command: list[str],
    reductions: list[Reduction], *, chunkers: list[Chunker] | None = None, resume_dir: Path | None = None,
    previous: dict[str, Any] | None = None,
) -> Path:
    """Create or resume a run directory, mint each model in turn and write the manifest, timing and index.

    A new run gets a fresh directory under ``--runs-dir``. A resumed run
    must have been written by the same mintkit and reference code, runtime
    versions, device, schema and content policy files and chunkers. For
    folder sources, the runs directory (or the run itself) is excluded from
    the documents.

    The manifest's status is ``running`` while minting, then ``complete``,
    ``partial`` (interrupted) or ``failed``. Whatever happens, the
    evaluation inputs, ``timing.json``, the manifest and the runs index are
    written at the end. Checkpoints are deleted after a successful run
    unless ``--keep-checkpoints``.

    Args:
        source: The document source.
        args: The validated mint settings; ``card_issued_unix`` is set if missing.
        models: ``{alias: spec}``, or ``{"no-embed": None}``.
        command: The command line recorded in the manifest.
        reductions: The reductions to produce.
        chunkers: The ``--chunkers``, or None.
        resume_dir: The run directory to resume, or None for a new run.
        previous: The resumed run's manifest, or None.

    Returns:
        The run directory.

    Raises:
        ValueError: If a resume is not possible (no checkpoint, or something
            that affects the output changed).
        RuntimeError: If minting failed; the message names the run directory.
        KeyboardInterrupt: Re-raised after the partial run is saved.
    """
    started = manifest.utc_now()
    args.card_issued_unix = args.card_issued_unix or int(started.timestamp())
    machine = manifest.machine_info(args.device, args.host_label)
    software = manifest.software_info()
    input_hashes = {
        name: sha256_file(Path(path))
        for name in ("schema", "content_policy") if (path := getattr(args, name))
    }
    run_root = args.runs_dir.expanduser().resolve()
    run_dir = resume_dir or run_root / manifest.make_run_id(started, machine["host_label"])
    if not resume_dir:
        run_dir.mkdir(parents=True)
    elif any(previous["software"].get(key) != software.get(key) for key in (
        "reference_sha256", "mintkit_sha256", "numpy", "torch", "sentence-transformers", "transformers", "zstandard",
    )) or previous["machine"].get("device") != machine.get("device"):
        raise ValueError("Mintkit code, runtime, or device changed since the checkpoint was written")
    if isinstance(source, FolderSource):
        run_root = run_dir.parent
        if run_root != source.root and run_root.is_relative_to(source.root):
            source.excluded_dirs.add(run_root)
        else:
            source.excluded_dirs.add(run_dir)
        source.excluded_files.update(run_root / name for name in ("INDEX.tsv", ".index.lock", ".index.pending"))

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
              if key not in {"subcommand", "resume", "config", "replayed_precisions", "replayed_chunkers", "has_replayed_chunkers"}}
    config["split"] = args.split or "none"
    config["model_specs"] = {alias: asdict(spec) if spec else None for alias, spec in models.items()}
    run = previous or {
        "schema": "mintkit-run-1", "run_id": run_dir.name, "started_utc": started.isoformat(),
        "command": command, "cwd": str(Path.cwd()), "machine": machine, "software": software,
        "source": {"spec": source.name, "sampling": args.sample, "seed": args.seed, "split": args.split},
        "config": config, "input_sha256": input_hashes, "outputs": {},
    }
    with exclusive_run(run_dir):
        if previous:
            current = read_run(run_dir, allow_partial=True)
            if current["status"] == "complete" or not (run_dir / ".checkpoints").is_dir():
                raise ValueError("The run has no resumable checkpoint")
            if current.get("input_sha256") != input_hashes:
                raise ValueError("Schema or content policy changed since the checkpoint was written")
            if current.get("config", {}).get("chunkers") != config.get("chunkers"):
                raise ValueError("Chunkers changed since the checkpoint was written")
            run = current
        run.update(status="running", finished_utc=None)
        run.pop("error", None)
        manifest.write_manifest(run_dir, run)
        timing_data = {}
        text_cache = TextCache(args.text_cache_mb) if len(models) > 1 and args.text_cache_mb else None
        minted = set()
        try:
            selection = select(source, args.sample, split=args.split, seed=args.seed)
            judged_ids = {doc_id for judgments in selection.qrels.values() for doc_id in judgments}
            with (run_dir / "failures.jsonl").open("w", encoding="utf-8") as failures:
                for index, (alias, spec) in enumerate(models.items()):
                    docs, error = _mint_model(
                        run_dir, run, selection, alias, spec, reductions, chunkers, args, source, failures,
                        index == 0, judged_ids, timing_data, text_cache,
                    )
                    minted.update(docs)
                    failures.flush()
                    manifest.write_manifest(run_dir, run)
                    if error is not None:
                        raise error
            run["source"]["describe"] = source.describe()
            run["source"]["doc_count"] = next(iter(run["outputs"].values()))["documents"]
            if args.record_docs:
                run["source"]["docs_file"] = "docs.tsv"
            run["status"] = "complete"
        except KeyboardInterrupt:
            run["status"] = "partial"
            raise
        except Exception as exc:
            run.update(status="failed", error=str(exc))
            raise RuntimeError(f"{run_dir}: {exc}") from exc
        finally:
            if "selection" in locals():
                run["source"]["queries_dropped"] = _write_retrieval_inputs(run_dir, selection, minted)
            (run_dir / "timing.json").write_text(json.dumps(timing_data, indent=2) + "\n", encoding="utf-8")
            run["finished_utc"] = manifest.utc_now().isoformat()
            manifest.write_manifest(run_dir, run)
            manifest.append_run_index(run_dir, run)
        if not args.keep_checkpoints:
            shutil.rmtree(run_dir / ".checkpoints")
    return run_dir
