"""Vector-search backend interface and implementations."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np


@dataclass(frozen=True)
class BuildStats:
    """Index build time and the memory or disk it uses.

    Attributes:
        seconds: The build time.
        ram_bytes: Host memory held by the index.
        vram_bytes: Accelerator memory held by the index.
        disk_bytes: On-disk size searched in place (memory-mapped backends).
    """
    seconds: float
    ram_bytes: int = 0
    vram_bytes: int = 0
    disk_bytes: int = 0


class Backend(ABC):
    """A vector search backend: build an index over a matrix, then return top-k (scores, ordinals).

    Scores are inner products; with normalised vectors they are cosine
    similarities. Ordinals are row numbers of the indexed matrix.

    Attributes:
        exact: Whether results are exact (approximate backends are compared
            to the reference by recall instead of identity).
    """
    exact = True

    def __init__(self, name: str, **params: Any) -> None:
        """Store the backend name and its parameters.

        Args:
            name: The backend name, such as ``numpy`` or ``faiss-ivf``.
            **params: Backend options (``block_size``, ``dtype``, ``device``,
                ``nprobe``, ``efSearch``, ...), also reported in results.
        """
        self.name = name
        self._params = params

    def params(self) -> dict[str, Any]:
        """Return a copy of the backend parameters (including any set while building)."""
        return self._params.copy()

    @abstractmethod
    def build(self, matrix: Any) -> BuildStats:
        """Index a matrix of document vectors.

        Args:
            matrix: A ``(rows, dim)`` array-like (a NumPy array, a memmap or
                a :class:`retrieve.matrix.CardMatrix`).

        Returns:
            The build time and memory use.
        """
        ...

    @abstractmethod
    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Find the best matches of each query.

        Args:
            queries: Query vectors, shape ``(queries, dim)``.
            k: The number of results per query.

        Returns:
            ``(scores, ordinals)``, each of shape ``(queries, min(k, rows))``,
            sorted by decreasing score.
        """
        ...


def topk(scores: np.ndarray, ordinals: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Select the k best candidates per row with deterministic tie-breaking.

    Candidates are ordered by decreasing score, then increasing ordinal; ties
    at the cutoff are resolved the same way, so every backend that sees the
    same scores returns the same ranking.

    Args:
        scores: Candidate scores, shape ``(rows, candidates)``.
        ordinals: Candidate ordinals: one shared row ``(candidates,)`` or one
            per score row ``(rows, candidates)``.
        k: The number of results per row (capped at the number of candidates).

    Returns:
        ``(scores, ordinals)`` as float32 and int64 arrays of shape ``(rows, k)``.
    """
    width = scores.shape[1]
    k = min(k, width)
    if not k:
        return scores[:, :0], np.empty(scores[:, :0].shape, dtype=np.int64)
    output_scores = np.empty((len(scores), k), dtype=np.float32)
    output_ids = np.empty((len(scores), k), dtype=np.int64)
    candidates = np.argpartition(scores, width - k, axis=1)[:, width - k:] if k < width else None
    for index, row in enumerate(scores):
        ids = ordinals if ordinals.ndim == 1 else ordinals[index]
        if candidates is None:
            chosen = np.arange(width)
        else:
            chosen = candidates[index]
            cutoff = row[chosen].min()
            better = chosen[row[chosen] > cutoff]
            ties = np.flatnonzero(row == cutoff)
            ties = ties[np.argsort(ids[ties], kind="stable")[:k - len(better)]]
            chosen = np.concatenate((better, ties))
        order = np.lexsort((ids[chosen], -row[chosen]))
        output_scores[index] = row[chosen][order]
        output_ids[index] = ids[chosen][order]
    return output_scores, output_ids


class Dense(Backend):
    """Exact block-wise inner-product search over an mmap'd or in-memory matrix.

    Named ``numpy`` it copies the matrix into RAM in the configured dtype;
    named ``mmap`` it searches the given (usually memory-mapped) matrix in place.
    """
    def build(self, matrix: Any) -> BuildStats:
        """Copy the matrix into RAM (``numpy``) or keep a reference to it (``mmap``).

        Args:
            matrix: The document vectors.

        Returns:
            Build statistics: RAM for ``numpy``; for ``mmap`` the size of the
            backing files (or the matrix's ``nbytes``).
        """
        started = perf_counter()
        if self.name == "numpy":
            self.matrix = np.array(matrix, dtype=self._params["dtype"], order="C", copy=True)
            return BuildStats(perf_counter() - started, ram_bytes=self.matrix.nbytes)
        self.matrix = matrix
        paths = getattr(matrix, "paths", ())
        disk = sum(path.stat().st_size for path in paths)
        if not disk:
            disk = getattr(matrix, "nbytes", 0)
        return BuildStats(perf_counter() - started, disk_bytes=disk)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Score ``block_size`` rows at a time and merge each block's top-k into the running result.

        Args:
            queries: Query vectors, shape ``(queries, dim)``.
            k: The number of results per query.

        Returns:
            ``(scores, ordinals)`` of shape ``(queries, min(k, rows))``.
        """
        block_size = self._params["block_size"]
        if hasattr(self.matrix, "blocks"):
            blocks = self.matrix.blocks(block_size)
        else:
            blocks = ((start, self.matrix[start:start + block_size]) for start in range(0, len(self.matrix), block_size))
        result = (np.empty((len(queries), 0), dtype=np.float32), np.empty((len(queries), 0), dtype=np.int64))
        for start, block in blocks:
            scores = queries @ np.asarray(block, dtype=np.float32).T
            values, ids = topk(scores, np.arange(start, start + len(block)), k)
            result = topk(np.concatenate((result[0], values), axis=1), np.concatenate((result[1], ids), axis=1), k)
        return result


class TorchBackend(Backend):
    """Exact inner-product search on a torch device."""
    def _sync(self) -> None:
        """Wait for queued CUDA or MPS work so timings are accurate."""
        device = self._params["device"]
        if device.startswith("cuda"):
            self.torch.cuda.synchronize(device)
        elif device.startswith("mps"):
            self.torch.mps.synchronize()

    def build(self, matrix: Any) -> BuildStats:
        """Copy the matrix to the device in the configured dtype.

        Args:
            matrix: The document vectors.

        Returns:
            Build statistics, with the tensor size as RAM (CPU) or VRAM.

        Raises:
            ValueError: If torch is not installed.
        """
        started = perf_counter()
        try:
            import torch
        except ImportError as exc:
            raise ValueError("The torch backend requires the embed extra") from exc
        self.torch = torch
        dtype = getattr(torch, self._params["dtype"])
        self.matrix = torch.from_numpy(np.array(matrix, dtype=self._params["dtype"], copy=True)).to(
            device=self._params["device"], dtype=dtype,
        )
        self._sync()
        size = self.matrix.nelement() * self.matrix.element_size()
        cpu = self._params["device"] == "cpu"
        return BuildStats(perf_counter() - started, ram_bytes=size if cpu else 0, vram_bytes=0 if cpu else size)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Search block by block with ``torch.topk``.

        ``torch.topk`` breaks ties arbitrarily, so one extra candidate is
        fetched per block; rows where it ties with the last kept score are
        re-ranked on the CPU with :func:`topk`.

        Args:
            queries: Query vectors, shape ``(queries, dim)``.
            k: The number of results per query.

        Returns:
            ``(scores, ordinals)`` of shape ``(queries, min(k, rows))``.
        """
        torch = self.torch
        q = torch.as_tensor(queries, device=self.matrix.device, dtype=self.matrix.dtype)
        result = (np.empty((len(queries), 0), dtype=np.float32), np.empty((len(queries), 0), dtype=np.int64))
        step = self._params["block_size"]
        for start in range(0, len(self.matrix), step):
            scores = q @ self.matrix[start:start + step].T
            size = min(scores.shape[1], k)
            best, indices = torch.topk(scores, min(size + 1, scores.shape[1]), dim=1)
            values = best[:, :size].float().cpu().numpy()
            ids = indices[:, :size].cpu().numpy() + start
            if best.shape[1] > size:
                for row in torch.where(best[:, size - 1] == best[:, size])[0].tolist():
                    values[row], ids[row] = (value[0] for value in topk(
                        scores[row:row + 1].float().cpu().numpy(), np.arange(start, start + scores.shape[1]), size,
                    ))
            result = topk(np.concatenate((result[0], values), axis=1), np.concatenate((result[1], ids), axis=1), k)
        self._sync()
        return result


class FaissBackend(Backend):
    """FAISS flat (exact), IVF or HNSW inner-product index.

    The variant is chosen by name: ``faiss-flat``, ``faiss-ivf`` (parameter
    ``nprobe``) or ``faiss-hnsw`` (parameter ``efSearch``).
    """
    @property
    def exact(self) -> bool:
        """True only for faiss-flat."""
        return self.name == "faiss-flat"

    def build(self, matrix: Any) -> BuildStats:
        """Build the FAISS index and add the vectors in blocks of 8192.

        IVF uses ``max(1, min(4 * sqrt(n), n // 32))`` lists and is trained on
        a seeded sample of up to 256 vectors per list; ``nlist`` is added to
        the reported parameters. HNSW uses M=32 and efConstruction=200.

        Args:
            matrix: The document vectors.

        Returns:
            Build statistics with an estimate of the index RAM.

        Raises:
            ValueError: If faiss is not installed.
        """
        started = perf_counter()
        try:
            import faiss
        except ImportError as exc:
            raise ValueError("FAISS backends require the faiss extra") from exc
        self.faiss = faiss
        n, dim = matrix.shape
        if self.name == "faiss-flat":
            self.index = faiss.IndexFlatIP(dim)
        elif self.name == "faiss-ivf":
            nlist = max(1, min(int(4 * np.sqrt(n)), n // 32))
            self.index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, nlist, faiss.METRIC_INNER_PRODUCT)
            rng = np.random.default_rng(20260910)
            ids = rng.choice(n, size=min(n, 256 * nlist), replace=False)
            training = np.ascontiguousarray(matrix[ids], dtype=np.float32)
            self.index.cp.seed = 20260910
            self.index.train(training)
            self.index.nprobe = min(self._params["nprobe"], nlist)
            self._params["nlist"] = nlist
        else:
            self.index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efConstruction = 200
            self.index.hnsw.efSearch = self._params["efSearch"]
        for start in range(0, n, 8192):
            self.index.add(np.ascontiguousarray(matrix[start:start + 8192], dtype=np.float32))
        graph = n * 32 * 2 * 4 if self.name == "faiss-hnsw" else n * 8 if self.name == "faiss-ivf" else 0
        return BuildStats(perf_counter() - started, ram_bytes=n * dim * 4 + graph)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Search the index.

        For the exact flat index one extra result is fetched; where it ties
        with the k-th, a range search collects every tied candidate so the
        cutoff is resolved deterministically by :func:`topk`.

        Args:
            queries: Query vectors, shape ``(queries, dim)``.
            k: The number of results per query.

        Returns:
            ``(scores, ordinals)`` of shape ``(queries, min(k, rows))``.
        """
        q = np.ascontiguousarray(queries, dtype=np.float32)
        target = min(k, self.index.ntotal)
        extra = 1 if self.exact and target < self.index.ntotal else 0
        scores, ids = self.index.search(q, target + extra)
        if extra:
            for row in np.flatnonzero(scores[:, target - 1] == scores[:, target]):
                threshold = np.nextafter(scores[row, target - 1], np.float32("-inf"))
                _, found_scores, found_ids = self.index.range_search(q[row:row + 1], float(threshold))
                scores[row, :target], ids[row, :target] = (value[0] for value in topk(found_scores[None], found_ids, target))
        return topk(scores[:, :target], ids[:, :target], target)


def make_backends(
    names: Iterable[str], devices: Iterable[str], dtype: str, block_size: int,
    nprobes: Iterable[int], ef_search: Iterable[int],
) -> Iterator[Backend]:
    """Create the backends to evaluate.

    The ``mmap`` baseline always comes first (it is the reference ranking).
    Then each requested backend once per parameter value: torch once per
    device, faiss-ivf once per nprobe, faiss-hnsw once per efSearch.
    Duplicate names are ignored, and an explicit ``mmap`` adds nothing.

    Args:
        names: The ``--backends``.
        devices: The ``--device`` values for the torch backend.
        dtype: ``float16`` or ``float32`` for the numpy and torch backends.
        block_size: Rows scored per block by the dense and torch backends.
        nprobes: The IVF ``nprobe`` values.
        ef_search: The HNSW ``efSearch`` values.

    Yields:
        Unbuilt backends.
    """
    yield Dense("mmap", block_size=block_size)
    for name in dict.fromkeys(names):
        if name == "numpy":
            yield Dense(name, block_size=block_size, dtype=dtype)
        elif name == "torch":
            for device in devices:
                yield TorchBackend(name, device=device, dtype=dtype, block_size=block_size)
        elif name == "faiss-flat":
            yield FaissBackend(name)
        elif name == "faiss-ivf":
            for nprobe in nprobes:
                yield FaissBackend(name, nprobe=nprobe)
        elif name == "faiss-hnsw":
            for value in ef_search:
                yield FaissBackend(name, efSearch=value)
