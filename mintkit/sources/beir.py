"""Load a local dataset in the BEIR JSONL/TSV format."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ._io import jsonl_rows, read_qrels_tsv, sha256_file
from .base import Doc, Qrels, Query, Source


class BEIRSource(Source):
    """A local BEIR dataset: ``corpus.jsonl``, ``queries.jsonl`` and ``qrels/<split>.tsv``.

    Corpus rows carry ``_id``, ``text`` and optionally ``title`` and
    ``metadata``; query rows carry ``_id`` and ``text``. Every TSV file under
    ``qrels/`` is a split (only if ``queries.jsonl`` exists).
    """

    def __init__(self, root: str | Path) -> None:
        """Resolve the dataset root.

        Args:
            root: The dataset directory (``~`` is expanded).

        Raises:
            FileNotFoundError: If ``corpus.jsonl`` is missing.
        """
        self.root = Path(root).expanduser().resolve()
        self.name = f"beir:{self.root.name or 'root'}"
        self.corpus_path = self.root / "corpus.jsonl"
        self.queries_path = self.root / "queries.jsonl"
        self._qrels: dict[str, Qrels] = {}
        if not self.corpus_path.is_file():
            raise FileNotFoundError(self.corpus_path)

    def iter_docs(self) -> Iterator[Doc]:
        """Yield the corpus documents in file order.

        Yields:
            A Doc per corpus row, with its title and ``metadata`` dict as meta.
        """
        for row in jsonl_rows(self.corpus_path):
            yield Doc(str(row["_id"]), text=row["text"], title=row.get("title"), meta=row.get("metadata") or {})

    def splits(self) -> list[str]:
        """List the splits that have a qrels file.

        Returns:
            The qrels file stems in sorted order, or an empty list if there is
            no ``queries.jsonl``.
        """
        if not self.queries_path.is_file():
            return []
        return [path.stem for path in sorted((self.root / "qrels").glob("*.tsv")) if path.is_file()]

    def _qrels_path(self, split: str) -> Path:
        """Return the qrels file of a split.

        Args:
            split: The split name.

        Returns:
            ``root/qrels/<split>.tsv``.

        Raises:
            ValueError: If the split does not exist.
        """
        if split not in self.splits():
            raise ValueError(f"Unknown BEIR split {split!r} in {self.root}")
        return self.root / "qrels" / f"{split}.tsv"

    def queries(self, split: str) -> list[Query]:
        """Return the queries judged in a split.

        BEIR keeps all queries in one shared file, so it is filtered down to
        the query ids that appear in the split's qrels.

        Args:
            split: The split name.

        Returns:
            The split's queries in ``queries.jsonl`` order.
        """
        # BEIR's query file is shared by all splits.
        query_ids = self.qrels(split).keys()
        return [
            Query(str(row["_id"]), row["text"])
            for row in jsonl_rows(self.queries_path) if str(row["_id"]) in query_ids
        ]

    def qrels(self, split: str) -> Qrels:
        """Return the judgments of a split, reading the file once and caching it.

        Args:
            split: The split name.

        Returns:
            Judgments as ``{qid: {doc_id: grade}}``.
        """
        if split not in self._qrels:
            self._qrels[split] = read_qrels_tsv(self._qrels_path(split))
        return self._qrels[split]

    def describe(self) -> dict[str, Any]:
        """Describe the dataset for the run manifest.

        Returns:
            ``root`` and the SHA-256 ``files`` digests of the corpus and, if
            any split was read, the query file and the qrels files used.
        """
        files = [self.corpus_path]
        if self._qrels:
            files.append(self.queries_path)
            files.extend(self._qrels_path(split) for split in self._qrels)
        return {"root": str(self.root), "files": {str(path): sha256_file(path) for path in files}}
