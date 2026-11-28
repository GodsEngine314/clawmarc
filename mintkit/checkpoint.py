"""Commit complete input windows so resume preserves encoder batch composition."""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import zstandard

if TYPE_CHECKING:
    from .sources.base import Doc


@contextmanager
def exclusive_run(run_dir: Path) -> Iterator[None]:
    """Hold an exclusive lock on a run directory for the duration of a ``with`` block.

    The lock is a non-blocking ``flock`` on ``run_dir/.lock``, so a second mint,
    reduce or eval on the same run fails at once instead of waiting. On
    non-POSIX systems the lock file is created but no lock is taken.

    Args:
        run_dir: The run directory to lock. It must already exist.

    Yields:
        Nothing; the lock is held until the ``with`` block exits.

    Raises:
        ValueError: If another process already holds the lock.
    """
    with (run_dir / ".lock").open("a") as stream:
        if os.name == "posix":
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Run is already active: {run_dir}") from exc
        yield


def window_identity(docs: Iterable[Doc]) -> str:
    """Fingerprint one input window so a resumed run can detect source changes.

    For each document the hash covers its id, its title and either the SHA-256
    of its inline text or, for file documents, the file's size, mtime and
    ctime (or None if the file cannot be stat'ed). Documents whose title is
    not embedded add a marker, so changing ``embed_title`` changes the identity.

    Args:
        docs: The documents of the window, in source order.

    Returns:
        The hex SHA-256 digest of the window.
    """
    digest = hashlib.sha256()
    for doc in docs:
        if doc.path is None:
            payload = hashlib.sha256(doc.text.encode("utf-8")).hexdigest()
        else:
            try:
                stat = doc.path.stat()
                payload = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            except OSError:
                payload = None
        row = [doc.doc_id, doc.title, payload] + ([] if doc.embed_title else ["title-not-embedded"])
        digest.update((json.dumps(row, ensure_ascii=False) + "\n").encode())
    return digest.hexdigest()


class Journal:
    """Append-only sequence of zstd-compressed checkpoint windows, one file per committed window.

    Window ``N`` is stored as ``{N:012d}.json.zst``. Its first line is a JSON
    header ``{"identity": ...}`` (see :func:`window_identity`) and every further
    line is one JSON row describing a document (its signed results or its
    failure). Rows are replayed in order to rebuild the run's outputs.
    """

    def __init__(self, directory: Path) -> None:
        """Open (creating if needed) a checkpoint directory and list its windows.

        Args:
            directory: The directory holding the window files.

        Raises:
            ValueError: If the window files are not numbered 0, 1, 2, ... without gaps.
        """
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.windows = sorted(directory.glob("*.json.zst"))
        if any(path.name != f"{index:012d}.json.zst" for index, path in enumerate(self.windows)):
            raise ValueError(f"Nonconsecutive checkpoints in {directory}")

    @staticmethod
    @contextmanager
    def _open(path: Path) -> Iterator[TextIO]:
        """Open a compressed window file for reading.

        Args:
            path: The ``.json.zst`` window file.

        Yields:
            A UTF-8 text stream over the decompressed lines.
        """
        with path.open("rb") as raw, io.TextIOWrapper(
            zstandard.ZstdDecompressor().stream_reader(raw, closefd=False), encoding="utf-8",
        ) as stream:
            yield stream

    def identity(self, index: int) -> str:
        """Return the source identity recorded in a window's header.

        Args:
            index: The zero-based window number.

        Returns:
            The identity string written by :meth:`commit`.
        """
        with self._open(self.windows[index]) as stream:
            return json.loads(stream.readline())["identity"]

    def commit(self, identity: str, rows: Iterable[dict[str, Any]]) -> None:
        """Durably append a new window to the journal.

        The window is written to a ``.pending`` file, flushed and fsynced,
        then renamed into place; the directory is fsynced too on POSIX. A crash
        therefore leaves either the complete window or no window at all.

        Args:
            identity: The window's source identity, from :func:`window_identity`.
            rows: One JSON-serialisable row per document of the window.
        """
        path = self.directory / f"{len(self.windows):012d}.json.zst"
        pending = path.with_suffix(".pending")
        with pending.open("wb") as raw:
            with zstandard.ZstdCompressor().stream_writer(raw, closefd=False) as stream:
                stream.write((json.dumps({"identity": identity}) + "\n").encode())
                for row in rows:
                    stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
            raw.flush()
            os.fsync(raw.fileno())
        pending.replace(path)
        if os.name == "posix":
            fd = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        self.windows.append(path)

    def rows(self) -> Iterator[dict[str, Any]]:
        """Yield every committed document row, window by window, skipping the headers.

        Yields:
            The decoded JSON row of each document in commit order.
        """
        for window in self.windows:
            with self._open(window) as stream:
                next(stream)
                for line in stream:
                    yield json.loads(line)
