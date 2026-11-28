"""Evaluate vector retrieval on real and optionally scaled collections."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np

from . import _ref
from .benchmark import append_rows
from .models import ModelSpec, resolve_models
from .operations import read_run, variants
from .reductions import normalize
from .retrieve.backends import make_backends
from .retrieve.matrix import CardMatrix, advisory_evict, card_rows, export_variant, write_strided
from .retrieve.metrics import agreement, ir_metrics, lexical_rankings, rescore
from .sources._io import read_qrels_tsv

if TYPE_CHECKING:
    from .retrieve.backends import Backend
    from .sources.base import Qrels

RESULT_FIELDS = (
    "schema", "run_id", "host", "cpu", "gpus", "model", "reduction", "dim", "backend", "params",
    "size", "synthetic", "k", "index_seconds", "load_seconds", "query_qps", "p50_ms", "p99_ms",
    "MRR@10", "nDCG@10", "R@10", "R@100", "reference_agreement",
)


def _ids(path: Path) -> list[str]:
    """Read the ``doc_id`` column of an ids TSV.

    Args:
        path: A ``docs.ids.tsv`` or ``docs.ordinal.tsv`` file.

    Returns:
        The document ids in row (ordinal) order.
    """
    with path.open(encoding="utf-8", newline="") as stream:
        return [row["doc_id"] for row in csv.DictReader(stream, delimiter="\t")]


def _collections(
    run_dir: Path, model: str, label: str, root: Path, output: dict[str, Any],
) -> tuple[np.ndarray, list[str], np.ndarray | None]:
    """Load the document vectors of one output.

    Card outputs are first exported (see :func:`retrieve.matrix.export_variant`)
    to ``export/<model>/<label>``. The full-width float32 matrix from
    ``vectors/`` is preferred when it exists; otherwise the exported card
    vectors are used.

    Args:
        run_dir: The run directory.
        model: The model alias.
        label: The output label.
        root: The output's card directory.
        output: The output's manifest entry.

    Returns:
        ``(matrix, ids, packed)``: the vectors used for evaluation
        (memory-mapped), the document id of each row, and the exported
        float16 card vectors (None for vector-only outputs).

    Raises:
        ValueError: If there are no vectors, or the card and full-width
            vectors list different documents.
    """
    full = run_dir / "vectors" / model / label
    matrix_path = full / "docs.f32.npy"
    export = run_dir / "export" / model / label
    packed = None
    if output["layout"] != "vectors":
        packed = export_variant(root, output, export)
    if matrix_path.is_file():
        matrix = np.load(matrix_path, mmap_mode="r", allow_pickle=False)
        ids = _ids(full / "docs.ids.tsv")
    else:
        matrix, ids = packed, _ids(export / "docs.ordinal.tsv")
    if matrix is None or len(matrix) != len(ids) or not len(ids):
        raise ValueError(f"No usable vectors for {model}/{label}")
    if packed is not None and (len(packed) != len(matrix) or _ids(export / "docs.ordinal.tsv") != ids):
        raise ValueError(f"Card and full-width vector ordinals differ for {model}/{label}")
    return matrix, ids, packed


def _queries(
    run_dir: Path, alias: str, config: dict[str, Any], queries: list[dict[str, str]], args: argparse.Namespace,
) -> tuple[np.ndarray, float, bool]:
    """Encode the run's queries with the model, reusing a cached matrix when the inputs are unchanged.

    The cache is ``queries/<alias>.f32.npy`` with a digest of the model
    spec, revision, query device and query texts in ``queries/<alias>.json``.
    Queries get the model's query prefix and its query task adapter.

    Args:
        run_dir: The run directory.
        alias: The model alias.
        config: The run's recorded mint config (model specs and revision).
        queries: The ``{"qid", "text"}`` queries from ``queries.jsonl``.
        args: The eval settings (``query_device``, ``allow_remote_code``).

    Returns:
        ``(vectors, seconds, cache hit)``: L2-normalised float32 query
        vectors of shape ``(queries, dim)``, the time spent, and whether the
        cache was used.

    Raises:
        ValueError: If the model needs remote code without
            ``--allow-remote-code``, or produced invalid vectors.
    """
    model_config = config.get("model_specs", {}).get(alias)
    revision = config.get("model_revision")
    spec = ModelSpec(**model_config) if model_config else resolve_models(
        [alias], allow_remote_code=args.allow_remote_code, revision=revision,
    )[alias]
    identity = json.dumps([asdict(spec), revision, args.query_device, queries], sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(identity.encode()).hexdigest()
    directory = run_dir / "queries"
    directory.mkdir(exist_ok=True)
    path = directory / f"{alias}.f32.npy"
    metadata = directory / f"{alias}.json"
    started = perf_counter()
    if metadata.is_file() and path.is_file() and metadata.read_text(encoding="utf-8").strip() == digest:
        vectors = np.load(path, allow_pickle=False)
        if vectors.shape == (len(queries), spec.dim):
            return vectors, perf_counter() - started, True
    if (spec.task_adapter or spec.remote_code) and not args.allow_remote_code:
        raise ValueError(f"Pass --allow-remote-code to evaluate a {alias} run")
    model = spec.load(args.query_device, query=True, revision=revision)
    vectors = model.encode(
        [spec.query_prefix + query["text"] for query in queries], normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    ).astype("<f4")
    if vectors.shape != (len(queries), spec.dim) or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid query vectors for {alias}")
    np.save(path, vectors, allow_pickle=False)
    metadata.write_text(digest + "\n", encoding="utf-8")
    return vectors, perf_counter() - started, False


def _quantize(
    work: Path, matrix: np.ndarray, dimension: int, count: int, *, packed: np.ndarray | None,
) -> np.ndarray:
    """Build the float16 working matrix that backends search.

    Rows are the first ``dimension`` components of each vector,
    renormalised (or the exported card vectors, when they already have that
    width). To simulate a larger collection, rows beyond the real ones are
    copies of real rows with small seeded Gaussian noise, renormalised.

    Args:
        work: A scratch directory; the matrix is written to ``docs.f16.npy`` there.
        matrix: The real document vectors.
        dimension: The width to evaluate at (an MRL truncation if smaller
            than the model's).
        count: The number of rows wanted (at least ``len(matrix)``).
        packed: Card vectors already at this width, or None.

    Returns:
        A float16 matrix of shape ``(count, dimension)``: ``packed`` itself
        when nothing needs to change, else a memory-mapped ``.npy``.
    """
    if count == len(matrix) and packed is not None:
        return packed
    output = np.lib.format.open_memmap(work / "docs.f16.npy", mode="w+", dtype="<f2", shape=(count, dimension))
    rng = np.random.default_rng(20260910)
    for start in range(0, len(matrix), 8192):
        end = min(len(matrix), start + 8192)
        output[start:end] = packed[start:end] if packed is not None else normalize(np.asarray(matrix[start:end, :dimension], dtype=np.float32))
    for start in range(len(matrix), count, 8192):
        end = min(count, start + 8192)
        ids = np.arange(start, end) % len(matrix)
        source = np.asarray(matrix[ids, :dimension], dtype=np.float32)
        source += rng.standard_normal(source.shape, dtype=np.float32) * np.float32(0.001)
        output[start:end] = normalize(source)
    output.flush()
    return output


def _batches(backend: Backend, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Search all queries in batches of 32.

    Args:
        backend: A built backend.
        queries: The query matrix.
        k: The number of results per query.

    Returns:
        ``(scores, ordinals)``, each of shape ``(queries, k)``.
    """
    pairs = [backend.search(queries[start:start + 32], k) for start in range(0, len(queries), 32)]
    return tuple(np.concatenate([pair[index] for pair in pairs]) for index in (0, 1))


def _latency(backend: Backend, queries: np.ndarray, width: int) -> dict[str, float]:
    """Measure single-query search latency.

    Args:
        backend: A built backend.
        queries: The queries to time, one search each.
        width: The number of results per search.

    Returns:
        ``{"p50_ms": ..., "p99_ms": ...}``.
    """
    times = []
    for query in queries:
        started = perf_counter()
        backend.search(query[None], width)
        times.append((perf_counter() - started) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p99_ms": float(np.percentile(times, 99))}


def _evaluate_scale(
    work: Path, root: Path, output: dict[str, Any], packed: np.ndarray | None, matrix: np.ndarray,
    ids: list[str], queries: np.ndarray, qids: list[str], qrels: Qrels, dim: int, count: int,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Evaluate every backend at one dimension and collection size.

    The ``mmap`` baseline searches the vectors in card-sized strides: the
    native shards themselves when evaluating real card vectors, else a
    strided copy. Other backends index the float16 working matrix. Each
    backend is built, warmed up, timed over all queries and a sample of
    single queries, and its ranking (exactly rescored, for exact backends) is
    scored against the qrels and compared with the first backend's ranking.

    Args:
        work: A scratch directory for the working matrices.
        root: The output's card directory.
        output: The output's manifest entry.
        packed: The exported card vectors, or None.
        matrix: The real document vectors.
        ids: The document id of each row.
        queries: The normalised query vectors at this dimension.
        qids: The query ids, in row order.
        qrels: The run's judgments.
        dim: The evaluated dimension.
        count: The collection size (larger than ``len(ids)`` for a synthetic scale-up).
        args: The eval settings (backends, devices, k values, ...).

    Returns:
        One record per backend and k: backend name and parameters, size,
        build statistics and times, throughput, latency, IR metrics and
        agreement with the reference backend.
    """
    synthetic = count > len(ids)
    native = packed if packed is not None and packed.shape[1] == dim else None
    build_started = perf_counter()
    working = _quantize(work, matrix, dim, count, packed=native)
    n = len(working)
    original = not synthetic and native is not None and output["layout"] == "shards"
    if original:
        mmap_matrix = CardMatrix(root, output, dim)
        paths = mmap_matrix.paths
    else:
        path = work / "vectors.strided"
        mmap_matrix = write_strided(path, working)
        paths = [path]
    matrix_build_s = perf_counter() - build_started
    requested_k = sorted(set(args.k))
    width = min(n, max(100, *requested_k) + 16)
    records, reference_raw, reference = [], None, None
    for backend in make_backends(args.backends, args.device, args.dtype, args.block_size, args.nprobe, args.ef_search):
        cold_hint = advisory_evict(paths) if backend.name == "mmap" else False
        cold_start = perf_counter()
        stats = backend.build(mmap_matrix if backend.name == "mmap" else working)
        backend.search(queries[:1], width)
        cold_s = perf_counter() - cold_start if cold_hint else None
        warm_start = perf_counter()
        backend.search(queries[:1], width)
        warm_s = perf_counter() - warm_start
        started = perf_counter()
        raw = _batches(backend, queries, width)
        seconds = perf_counter() - started
        ranked = rescore(queries, working, raw[1]) if backend.exact else raw
        if reference is None:
            reference_raw, reference = raw, ranked
        metrics = ir_metrics(ranked[1], qids, qrels, ids)
        latency_indices = np.linspace(0, len(queries) - 1, num=min(len(queries), args.latency_queries), dtype=int)
        latency = _latency(backend, queries[latency_indices], min(n, max(requested_k)))
        for k in requested_k:
            records.append({
                "backend": backend.name, "params": backend.params(), "size": n, "synthetic": synthetic,
                "k": k, "effective_k": min(n, k), "build": asdict(stats),
                "matrix_build_s": matrix_build_s, "load_seconds": cold_s,
                "warm_first_query_s": warm_s, "cold_first_query_s": cold_s,
                "cold_method": "posix_fadvise" if cold_hint else None,
                "query_qps": len(queries) / max(seconds, 1e-9), "latency_queries": len(latency_indices),
                **latency, "metrics": metrics,
                "agreement": agreement(
                    reference, ranked, qids, min(n, k), exact=backend.exact,
                    raw_reference=reference_raw, raw_actual=raw,
                ),
            })
    return records


def _collapse(matrix: np.ndarray) -> dict[str, float] | None:
    """Measure how spread out the document vectors are.

    A collapsed embedding (all vectors nearly the same) shows up as a mean
    pairwise cosine close to 1 with a tiny spread.

    Args:
        matrix: The document vectors.

    Returns:
        The ``mean`` and ``stddev`` of the pairwise cosine similarity over a
        seeded sample of up to 256 rows, or None with fewer than two rows.
    """
    rng = np.random.default_rng(20260910)
    rows = rng.choice(len(matrix), size=min(256, len(matrix)), replace=False)
    vectors = normalize(np.asarray(matrix[rows], dtype=np.float32))
    values = (vectors @ vectors.T)[np.triu_indices(len(vectors), 1)]
    return {"mean": float(values.mean()), "stddev": float(values.std())} if len(values) else None


def _run_to_run(
    other: Path | None, alias: str, label: str, ids: list[str], matrix: np.ndarray,
) -> dict[str, Any] | None:
    """Compare this output's vectors with the same output of another run.

    Documents are matched by id; the other run must have full-width vectors
    for ``<alias>/<label>``.

    Args:
        other: The ``--compare-run`` directory, or None.
        alias: The model alias.
        label: The output label.
        ids: This output's document ids.
        matrix: This output's vectors.

    Returns:
        None without a comparison run; otherwise the number of ``matched``
        documents and, if any, the ``mean`` and ``min`` cosine between
        matched vectors and the fraction whose float16 forms are bit-identical.

    Raises:
        ValueError: If the two runs' vector widths differ.
    """
    if other is None:
        return None
    root = other / "vectors" / alias / label
    peer = np.load(root / "docs.f32.npy", mmap_mode="r", allow_pickle=False)
    if peer.shape[1] != matrix.shape[1]:
        raise ValueError(f"Run comparison dimension mismatch for {alias}/{label}")
    positions = {doc_id: i for i, doc_id in enumerate(_ids(root / "docs.ids.tsv"))}
    matched = [(i, positions[doc_id]) for i, doc_id in enumerate(ids) if doc_id in positions]
    total, minimum, identical = 0.0, 1.0, 0
    for start in range(0, len(matched), 8192):
        left, right = np.asarray(matched[start:start + 8192]).T
        left_vectors, right_vectors = np.asarray(matrix[left], dtype=np.float32), np.asarray(peer[right], dtype=np.float32)
        score = np.sum(normalize(left_vectors) * normalize(right_vectors), axis=1)
        identical += int(np.count_nonzero(np.all(
            left_vectors.astype("<f2").view("<u2") == right_vectors.astype("<f2").view("<u2"), axis=1,
        )))
        total += float(score.sum(dtype=np.float64))
        minimum = min(minimum, float(score.min()))
    if not matched:
        return {"matched": 0}
    return {
        "matched": len(matched), "mean": total / len(matched), "min": minimum,
        "f16_bit_identical_fraction": identical / len(matched),
    }


def _lexical(
    run_dir: Path, alias: str, root: Path, output: dict[str, Any], ids: list[str],
    queries: list[dict[str, str]], qids: list[str], qrels: Qrels, args: argparse.Namespace,
) -> dict[str, Any]:
    """Score BM25 and TF-IDF baselines on the same documents and queries.

    Two texts are tried: ``card``, the body prefix stored on each card, and
    ``full``, the extracted text saved with ``--keep-full-text``.

    Args:
        run_dir: The run directory.
        alias: The model alias.
        root: The output's card directory.
        output: The output's manifest entry.
        ids: The document ids, in evaluation order.
        queries: The ``{"qid", "text"}`` queries.
        qids: The query ids.
        qrels: The run's judgments.
        args: The eval settings; nothing is computed without ``--lexical``.

    Returns:
        ``{text field: {"bm25": metrics, "tfidf": metrics}}``, with a
        ``status`` instead for a field whose text is missing or incomplete.
    """
    if not args.lexical:
        return {}
    text_by_field = {}
    if output["layout"] != "vectors":
        text_by_field["card"] = {
            row["doc_id"]: _ref.unpack_basic(card)["body_prefix"] for row, card in card_rows(root, output)
        }
    full = run_dir / "text" / f"{alias}.jsonl"
    if full.is_file():
        with full.open(encoding="utf-8") as stream:
            text_by_field["full"] = {doc["doc_id"]: doc["text"] for doc in map(json.loads, stream)}
    results: dict[str, Any] = {} if full.is_file() else {"full": {"status": "not recorded"}}
    for field, docs in text_by_field.items():
        if any(doc_id not in docs for doc_id in ids):
            results[field] = {"status": "incomplete text coverage"}
            continue
        rankings = lexical_rankings([docs[doc_id] for doc_id in ids], [query["text"] for query in queries], min(len(ids), 100))
        results[field] = {name: ir_metrics(ranks, qids, qrels, ids) for name, ranks in rankings.items()}
    return results


def evaluate(args: argparse.Namespace) -> int:
    """Evaluate a run under its exclusive lock.

    Args:
        args: The ``eval`` settings (see :func:`_evaluate`).

    Returns:
        The number of rows appended to the results CSV.
    """
    from .checkpoint import exclusive_run

    with exclusive_run(args.run_dir):
        return _evaluate(args)


def _evaluate(args: argparse.Namespace) -> int:
    """Evaluate every matching output of a run.

    For each output with vectors: the queries are encoded, and every
    requested dimension (MRL truncation) and collection size (real, and
    ``--scale-to`` if given) is evaluated with every backend. Collapse,
    run-to-run and lexical checks are added, the details are written to
    ``eval/<model>/<label>/results.json`` and one summary row per
    (dimension, size, backend, k) is appended to ``--output``.

    Args:
        args: The ``eval`` settings: ``run_dir``, the ``model``/``reduction``/
            ``chunker`` filters, ``dims``, ``scale_to``, ``backends``,
            ``device``, ``query_device``, ``k``, ``compare_run``, ``lexical``,
            ``output`` and the backend options.

    Returns:
        The number of rows appended.

    Raises:
        ValueError: If the run has no evaluation queries, ``--scale-to`` is
            smaller than the collection, a requested dimension is unsupported
            for an explicitly selected model, or no output was evaluated.
    """
    run_dir = args.run_dir
    run = read_run(run_dir)
    source = run_dir / "queries.jsonl"
    if not source.is_file():
        raise ValueError("Run has no sampled evaluation queries")
    queries = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    if not queries:
        raise ValueError("Run has no queries with a relevant document in the sample")
    qids = [query["qid"] for query in queries]
    qrels = read_qrels_tsv(run_dir / "qrels.tsv")
    rows = []
    for alias, label, root, output in variants(
        run_dir, run, model=args.model, reduction=args.reduction, chunker=getattr(args, "chunker", None),
    ):
        if not output.get("model") or output.get("vectors", output["cards"]) == 0:
            continue
        matrix, ids, packed = _collections(run_dir, alias, label, root, output)
        if args.scale_to is not None and args.scale_to < len(ids):
            raise ValueError("--scale-to must be at least the size of the real collection")
        queries_f32, query_s, cached = _queries(run_dir, alias, run["config"], queries, args)
        dims = sorted(set(args.dims or [output.get("card_dim") or matrix.shape[1]]), reverse=True)
        unavailable = [dim for dim in dims if dim > matrix.shape[1]]  # write_strided widens records past a card
        if args.model and unavailable:
            raise ValueError(f"Unsupported dimensions for {alias}: {unavailable}")
        records = []
        for dim in (dim for dim in dims if dim not in unavailable):
            q = normalize(queries_f32[:, :dim])
            for size in sorted({len(ids), args.scale_to or len(ids)}):
                with tempfile.TemporaryDirectory(prefix=".eval-", dir=run_dir) as directory:
                    records.extend({"dim": dim, **item} for item in _evaluate_scale(
                        Path(directory), root, output, packed, matrix, ids, q, qids, qrels, dim, size, args,
                    ))
        details = {
            "query_encoding_s": query_s, "query_cache_hit": cached, "collapse": _collapse(matrix),
            "run_to_run": _run_to_run(args.compare_run, alias, label, ids, matrix),
            "lexical": _lexical(run_dir, alias, root, output, ids, queries, qids, qrels, args),
            "unavailable_dimensions": unavailable, "results": records,
        }
        results = run_dir / "eval" / alias / label
        results.mkdir(parents=True, exist_ok=True)
        pending = results / "results.json.tmp"
        pending.write_text(json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(results / "results.json")
        machine = run["machine"]
        for item in records:
            rows.append({
                "schema": "mintkit-retrieval-1", "run_id": run["run_id"], "host": machine["host_label"],
                "cpu": machine["cpu"], "gpus": json.dumps(machine.get("gpus", [])), "model": alias, "reduction": label,
                **{key: item[key] for key in ("dim", "backend", "size", "synthetic", "k", "load_seconds", "query_qps", "p50_ms", "p99_ms")},
                "params": json.dumps(item["params"], sort_keys=True), "index_seconds": item["build"]["seconds"],
                **{key: value for key, value in item["metrics"].items() if key in RESULT_FIELDS},
                "reference_agreement": item["agreement"].get("identical_fraction", item["agreement"].get("recall_at_k")),
            })
    if not rows:
        raise ValueError("No vector output matched the evaluation")
    append_rows(args.output, RESULT_FIELDS, rows)
    return len(rows)
