"""Read documents lazily from a directory, with optional TSV judgments."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ._io import read_qrels_tsv, read_queries_tsv, sha256_file
from .base import Doc, Qrels, Query, Source


class FolderSource(Source):
    """Files under a directory as documents, with optional ``queries.tsv`` and ``qrels.tsv``.

    Each matching file becomes a path Doc whose id is its POSIX path relative
    to the root; text is extracted later by the reference ``prepare_card``.
    If judgments exist they form a single split named ``default``.

    Attributes:
        excluded_dirs: Directories to skip, filled in by the pipeline (for
            example the runs directory when it lives inside the root).
        excluded_files: Individual files to skip (such as the runs ``INDEX.tsv``).
    """

    def __init__(
        self, root: str | Path, *, glob: str = "*", queries_path: Path | None = None,
        qrels_path: Path | None = None, include_hidden: bool = False,
    ) -> None:
        """Resolve the root, the glob and the optional judgment files.

        Args:
            root: The document directory.
            glob: The file pattern. Without a ``/`` it is matched recursively
                (``**/<glob>``); with one it is used relative to the root as is.
            queries_path: A queries TSV to use instead of ``root/queries.tsv``.
            qrels_path: A qrels TSV to use instead of ``root/qrels.tsv``.
            include_hidden: Also read files and directories whose names start with a dot.

        Raises:
            ValueError: If the root is not a directory.
            FileNotFoundError: If an explicit queries or qrels path does not exist.
        """
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"Folder does not exist: {self.root}")
        self.name = f"folder:{self.root.name or 'root'}"
        self.glob = glob
        self.include_hidden = include_hidden
        self.queries_path = self._optional_file(queries_path, "queries.tsv")
        self.qrels_path = self._optional_file(qrels_path, "qrels.tsv")
        self.excluded_dirs: set[Path] = set()
        self.excluded_files: set[Path] = set()

    def _optional_file(self, override: Path | None, default: str) -> Path | None:
        """Locate an optional judgment file.

        Args:
            override: An explicit path, which must exist.
            default: The file name to look for in the root when there is no override.

        Returns:
            The resolved override, the default file if it exists, or None.

        Raises:
            FileNotFoundError: If the override does not exist.
        """
        if override is not None:
            path = Path(override).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            return path
        path = self.root / default
        return path if path.is_file() else None

    def iter_docs(self) -> Iterator[Doc]:
        """Yield the matching files in sorted path order.

        Skipped: hidden paths (unless ``include_hidden``), the judgment files,
        anything in ``excluded_dirs``/``excluded_files``, non-files and files
        inside a directory that holds a mintkit run manifest (so runs written
        into the folder are never minted as documents).

        Yields:
            A path Doc per file, with the relative POSIX path as its id.
        """
        pattern = self.glob if "/" in self.glob else f"**/{self.glob}"
        metadata = {self.queries_path, self.qrels_path}
        checked: dict[Path, bool] = {}
        for path in sorted(self.root.glob(pattern)):
            relative = path.relative_to(self.root)
            if not self.include_hidden and any(part.startswith(".") for part in relative.parts):
                continue
            if path in metadata or path in self.excluded_files or not path.is_file():
                continue
            if any(path.is_relative_to(parent) for parent in self.excluded_dirs):
                continue
            if any(self._generated(parent, checked) for parent in path.parents if parent.is_relative_to(self.root) and parent != self.root):
                continue
            yield Doc(relative.as_posix(), path=path)

    @staticmethod
    def _generated(directory: Path, checked: dict[Path, bool]) -> bool:
        """Tell whether a directory is a mintkit run (has a ``mintkit-run-1`` manifest).

        Args:
            directory: The directory to test.
            checked: A cache of earlier answers, updated in place.

        Returns:
            True if ``directory/manifest.json`` is a mintkit run manifest.
        """
        if directory not in checked:
            try:
                meta = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
                checked[directory] = isinstance(meta, dict) and meta.get("schema") == "mintkit-run-1"
            except (OSError, ValueError):
                checked[directory] = False
        return checked[directory]

    def splits(self) -> list[str]:
        """List the query splits.

        Returns:
            ``["default"]`` if a queries or qrels file exists, else an empty list.
        """
        return ["default"] if self.queries_path or self.qrels_path else []

    def queries(self, split: str) -> list[Query]:
        """Return the queries from the queries TSV.

        Args:
            split: The split name; only ``default`` has queries.

        Returns:
            The queries, or an empty list for another split or without a file.
        """
        return read_queries_tsv(self.queries_path) if split == "default" and self.queries_path else []

    def qrels(self, split: str) -> Qrels:
        """Return the judgments from the qrels TSV.

        Args:
            split: The split name; only ``default`` has judgments.

        Returns:
            Judgments as ``{qid: {doc_id: grade}}``, or empty for another
            split or without a file.
        """
        return read_qrels_tsv(self.qrels_path) if split == "default" and self.qrels_path else {}

    def describe(self) -> dict[str, Any]:
        """Describe the folder for the run manifest.

        Returns:
            ``root``, ``glob``, ``include_hidden`` and the SHA-256 ``files``
            digests of the judgment files.
        """
        files = [path for path in (self.queries_path, self.qrels_path) if path is not None]
        return {
            "root": str(self.root),
            "glob": self.glob,
            "include_hidden": self.include_hidden,
            "files": {str(path): sha256_file(path) for path in files},
        }
