"""Stream MLDR corpus and split files from disk or the Hugging Face Hub."""

import re
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from typing import Any

from ._io import jsonl_rows, sha256_file
from .base import Doc, Qrels, Query, Source

REPO_ID = "Shitao/MLDR"
SPLITS = ("train", "dev", "test")


class MLDRSource(Source):
    """MLDR (Multilingual Long-Document Retrieval) for one language.

    In ``corpus`` mode the documents are the whole language corpus. In
    ``positives`` mode they are the positive passages of one split, each
    yielded once; the source then only supports that split.

    Files are looked up as ``<root>/mldr-v1.0-<lang>/<name>.jsonl.gz`` (or
    ``.jsonl``) and downloaded from the Hub when missing.
    """

    def __init__(
        self, language: str, *, root: str | Path = "data/mldr", split: str = "dev",
        mode: str = "corpus", revision: str | None = None,
    ) -> None:
        """Validate the options; files are resolved lazily on first use.

        Args:
            language: A two- or three-letter MLDR language code, such as ``en``.
            root: The directory holding the ``mldr-v1.0-<lang>`` directories
                (or one such directory itself).
            split: The split whose positives are the documents in
                ``positives`` mode.
            mode: ``corpus`` or ``positives``.
            revision: A Hub revision to download missing files from. After a
                download it is replaced by the resolved snapshot commit.

        Raises:
            ValueError: For an invalid language code, split or mode.
        """
        if not re.fullmatch(r"[a-z]{2,3}", language):
            raise ValueError(f"Invalid MLDR language code {language!r}")
        if split not in SPLITS:
            raise ValueError(f"Unknown MLDR split {split!r}")
        if mode not in {"corpus", "positives"}:
            raise ValueError(f"Unknown MLDR mode {mode!r}")
        self.name = f"mldr:{language}"
        self.language = language
        self.mode = mode
        self.split = split
        self.document_split = split if mode == "positives" else None
        self.revision = revision
        self.directory = f"mldr-v1.0-{language}"
        self.root = Path(root).expanduser().resolve()
        self._files: dict[str, Path] = {}
        self._judgments: dict[str, tuple[list[Query], Qrels]] = {}

    def _file(self, name: str) -> Path:
        """Find a corpus or split file locally, downloading it from the Hub if absent.

        Args:
            name: ``corpus``, ``train``, ``dev`` or ``test``.

        Returns:
            The local path (``.jsonl.gz``, ``.jsonl`` or the Hub cache file),
            cached for later calls.

        Raises:
            ValueError: If the file is missing and huggingface_hub is not installed.
        """
        if name in self._files:
            return self._files[name]
        filename = f"{name}.jsonl.gz"
        local_dir = self.root if self.root.name == self.directory else self.root / self.directory
        path = local_dir / filename
        if not path.is_file():
            plain = path.with_suffix("")
            if plain.is_file():
                path = plain
            else:
                try:
                    hub = import_module("huggingface_hub")
                except ModuleNotFoundError as exc:
                    raise ValueError(f"{path} is missing; install the mldr extra to fetch it") from exc
                path = Path(hub.hf_hub_download(
                    repo_id=REPO_ID, repo_type="dataset",
                    filename=f"{self.directory}/{filename}", revision=self.revision,
                ))
                for parent in path.parents:
                    if parent.parent.name == "snapshots":
                        self.revision = parent.name
                        break
        self._files[name] = path
        return path

    def _split_data(self, split: str) -> tuple[list[Query], Qrels]:
        """Read a split's queries and positive judgments, once per split.

        Args:
            split: ``train``, ``dev`` or ``test``.

        Returns:
            The queries in file order and the judgments, where each query's
            positive passages have grade 1.

        Raises:
            ValueError: For an unknown split.
        """
        if split not in SPLITS:
            raise ValueError(f"Unknown MLDR split {split!r}")
        if split not in self._judgments:
            queries = []
            qrels: Qrels = {}
            for row in jsonl_rows(self._file(split)):
                qid = str(row["query_id"])
                queries.append(Query(qid, row["query"]))
                qrels[qid] = {str(passage["docid"]): 1 for passage in row["positive_passages"]}
            self._judgments[split] = queries, qrels
        return self._judgments[split]

    def iter_docs(self) -> Iterator[Doc]:
        """Yield the documents for the configured mode.

        Yields:
            In corpus mode, every corpus document; in positives mode, each
            positive passage of the split the first time it appears.
        """
        if self.mode == "corpus":
            for row in jsonl_rows(self._file("corpus")):
                yield Doc(str(row["docid"]), text=row["text"], title=row.get("title"))
            return
        seen: set[str] = set()
        for row in jsonl_rows(self._file(self.split)):
            for passage in row["positive_passages"]:
                doc_id = str(passage["docid"])
                if doc_id not in seen:
                    seen.add(doc_id)
                    yield Doc(doc_id, text=passage["text"], title=passage.get("title"))

    def splits(self) -> list[str]:
        """List the query splits.

        Returns:
            ``train``, ``dev`` and ``test``.
        """
        return list(SPLITS)

    def queries(self, split: str) -> list[Query]:
        """Return the queries of a split.

        Args:
            split: ``train``, ``dev`` or ``test``.

        Returns:
            The split's queries.
        """
        return self._split_data(split)[0]

    def qrels(self, split: str) -> Qrels:
        """Return the positive judgments of a split.

        Args:
            split: ``train``, ``dev`` or ``test``.

        Returns:
            Judgments as ``{qid: {doc_id: 1}}``.
        """
        return self._split_data(split)[1]

    def describe(self) -> dict[str, Any]:
        """Describe the source for the run manifest.

        Returns:
            The Hub ``repo``, ``language``, ``mode``, ``split``, the resolved
            ``revision`` and the SHA-256 ``files`` digests of the files read.
        """
        return {
            "repo": REPO_ID, "language": self.language, "mode": self.mode,
            "split": self.split, "revision": self.revision,
            "files": {
                str(path): sha256_file(path) for path in self._files.values()
            },
        }
