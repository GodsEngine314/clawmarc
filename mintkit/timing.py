"""Stage timing and resource samples for serial and threaded minting."""

import threading
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Any, Self

import numpy as np
import psutil


class Timing:
    """Stage busy times, per-document latency and periodic CPU, memory and GPU samples for one model pass.

    Use it as a context manager: entering starts a daemon thread that samples
    the process once a second, leaving stops it. Stages are named strings
    (``read``, ``prepare``, ``chunk``, ``embed``, ``pack_sign``, ``write`` and
    the overhead stages ``load``, ``warmup``, ``flush``); each accumulates
    ``[busy seconds, item count]``. All updates are thread-safe.
    """

    def __init__(self, device: str) -> None:
        """Start the clock and prepare (but do not start) the sampling thread.

        Args:
            device: The torch device string (``cpu``, ``cuda``, ``cuda:N`` or
                ``mps``); it decides how :meth:`synchronize` waits and whether
                GPU usage is sampled through NVML.
        """
        self.device = device
        self.started = time.perf_counter()
        self.stages: defaultdict[str, list[float]] = defaultdict(lambda: [0.0, 0])
        self.latency: list[float] = []
        self.cards_seen = 0
        self.samples: list[dict[str, Any]] = []
        self.depths: dict[str, int] = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def __enter__(self) -> Self:
        """Start the background sampling thread.

        Returns:
            This Timing object.
        """
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Signal the sampling thread to stop and wait for it."""
        self.stop.set()
        self.thread.join()

    def synchronize(self) -> None:
        """Block until queued CUDA or MPS work has finished; do nothing on the CPU."""
        if self.device.startswith(("cuda", "mps")):
            import torch

            if self.device.startswith("cuda"):
                torch.cuda.synchronize(self.device)
            else:
                torch.mps.synchronize()

    @contextmanager
    def measure(self, stage: str, count: int = 1, *, accelerator: bool = False) -> Iterator[None]:
        """Time a ``with`` block and add it to a stage.

        The elapsed time and ``count`` are added even if the block raises.

        Args:
            stage: The stage name to charge.
            count: How many items the block processed (documents, chunks, ...).
            accelerator: Synchronise the device before and after the block, so
                asynchronous GPU work is counted in this stage.

        Yields:
            Nothing.
        """
        if accelerator:
            self.synchronize()
        started = time.perf_counter()
        try:
            yield
        finally:
            if accelerator:
                self.synchronize()
            with self.lock:
                total = self.stages[stage]
                total[0] += time.perf_counter() - started
                total[1] += count

    def add(self, stage: str, seconds: float, count: int = 1) -> None:
        """Record busy time measured elsewhere, such as in a signing or planning process.

        Args:
            stage: The stage name to charge.
            seconds: The busy time to add.
            count: The number of items that time covered.
        """
        with self.lock:
            total = self.stages[stage]
            total[0] += seconds
            total[1] += count

    def record_latency(self, samples: Iterable[float]) -> None:
        """Record per-document latencies (seconds from read to journal commit).

        The first 100,000 samples are kept; after that each new sample
        replaces a pseudo-randomly chosen slot with decreasing probability
        (reservoir sampling), so memory stays bounded on very large corpora.

        Args:
            samples: One latency in seconds per finished document.
        """
        for elapsed in samples:
            self.cards_seen += 1
            if len(self.latency) < 100_000:
                self.latency.append(elapsed)
            else:
                # Keep latency memory bounded for very large corpora.
                slot = (self.cards_seen * 11400714819323198485 % 2**64) % self.cards_seen
                if slot < len(self.latency):
                    self.latency[slot] = elapsed

    def _sample(self) -> None:
        """Background loop: append one resource sample per second until stopped.

        Each sample holds the elapsed time, process CPU percent, RSS bytes, a
        copy of the current queue depths and, on CUDA with NVML available,
        GPU utilisation and used GPU memory.
        """
        process = psutil.Process()
        process.cpu_percent()
        nvml = None
        handle = None
        if self.device.startswith("cuda"):
            try:
                import pynvml

                pynvml.nvmlInit()
                nvml = pynvml
                handle = nvml.nvmlDeviceGetHandleByIndex(int(self.device.partition(":")[2] or "0"))
            except Exception:
                pass
        try:
            while not self.stop.wait(1):
                row = {
                    "elapsed_s": time.perf_counter() - self.started,
                    "cpu_percent": process.cpu_percent(), "rss_bytes": process.memory_info().rss,
                    "queues": self.depths.copy(),
                }
                if handle is not None:
                    try:
                        row["gpu_percent"] = nvml.nvmlDeviceGetUtilizationRates(handle).gpu
                        row["gpu_memory_bytes"] = nvml.nvmlDeviceGetMemoryInfo(handle).used
                    except nvml.NVMLError:
                        pass
                self.samples.append(row)
        finally:
            if nvml is not None:
                nvml.nvmlShutdown()

    def result(self, cards: int, workers: dict[str, int], tokens: int = 0, chunks: int = 0) -> dict[str, Any]:
        """Summarise the pass for ``timing.json``.

        Rates are computed over the steady-state time: wall time minus the
        ``load``, ``warmup``, ``flush`` and ``sampling`` stages. A stage's
        utilisation is its busy time divided by steady time and by its worker
        count; the most utilised stage is reported as the bottleneck.

        Args:
            cards: Documents minted in this session.
            workers: Worker count per stage; only stages listed here get a
                utilisation and can be the bottleneck.
            tokens: Body tokens embedded in this session.
            chunks: Chunks embedded in this session.

        Returns:
            A dict with ``wall_s``, ``steady_s``, per-stage ``stages`` stats
            (``busy_s``, ``items``, ``items_per_s`` and maybe ``utilization``),
            ``cards``, ``cards_per_s``, ``tokens_per_s``, ``chunks_per_s``,
            ``bottleneck``, the raw resource ``samples`` and ``latency_s``
            percentiles (p50, p90, p99; empty if no latency was recorded).
        """
        elapsed = time.perf_counter() - self.started
        overhead = sum(self.stages.get(stage, [0])[0] for stage in ("load", "warmup", "flush", "sampling"))
        steady = max(elapsed - overhead, 1e-9)
        stages = {}
        for stage, (seconds, items) in self.stages.items():
            stages[stage] = {"busy_s": seconds, "items": items, "items_per_s": items / seconds if seconds else 0}
            if stage in workers:
                stages[stage]["utilization"] = min(1.0, seconds / steady / workers[stage])
        active = [stage for stage in stages if "utilization" in stages[stage]]
        bottleneck = max(active, key=lambda stage: stages[stage]["utilization"], default=None)
        return {
            "wall_s": elapsed, "steady_s": steady, "stages": stages, "cards": cards,
            "cards_per_s": cards / steady, "tokens_per_s": tokens / steady, "chunks_per_s": chunks / steady,
            "bottleneck": bottleneck, "samples": self.samples,
            "latency_s": {f"p{p}": float(np.percentile(self.latency, p)) for p in (50, 90, 99)} if self.latency else {},
        }
