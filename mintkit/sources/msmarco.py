"""Adapt the ir_datasets MS MARCO passage collection."""

from collections.abc import Iterable, Iterator
from importlib import import_module
from importlib.metadata import version
from typing import Any

from .base import Doc, Qrels, Query, Source


class MSMarcoSource(Source):
    """MS MARCO passage ranking (8.8M passages) through the ``ir_datasets`` package.

    Requires the ``msmarco`` extra; ``ir_datasets`` downloads and caches the
    collection on first use.
    """

    DATASET = "msmarco-passage"
    SPLITS = ("train", "dev/small", "trec-dl-2019", "trec-dl-2020")

    def __init__(self, variant: str = "passage") -> None:
        """Select the collection variant.

        Args:
            variant: The collection variant; only ``passage`` is supported.

        Raises:
            ValueError: For any other variant.
        """
        if variant != "passage":
            raise ValueError(f"Unsupported MS MARCO variant {variant!r}; available: passage")
        self.name = f"msmarco:{variant}"

    def _load(self, split: str | None = None) -> Any:
        """Load the ir_datasets dataset object for the collection or one split.

        Args:
            split: A query split from :attr:`SPLITS`, or None for the passage collection.

        Returns:
            The ``ir_datasets`` dataset.

        Raises:
            ValueError: For an unknown split, or if ir_datasets is not installed.
        """
        if split is not None and split not in self.SPLITS:
            raise ValueError(f"Unknown MS MARCO passage split {split!r}")
        try:
            ir_datasets = import_module("ir_datasets")
        except ModuleNotFoundError as exc:
            raise ValueError("Install the msmarco extra to use MS MARCO") from exc
        return ir_datasets.load(f"{self.DATASET}/{split}" if split else self.DATASET)

    def iter_docs(self) -> Iterator[Doc]:
        """Yield every passage in collection order.

        Yields:
            A text Doc per passage, without a title.
        """
        for doc in self._load().docs_iter():
            yield Doc(str(doc.doc_id), text=doc.text)

    def get_docs(self, ids: Iterable[str]) -> Iterator[Doc]:
        """Look passages up by id in the ir_datasets docs store, without a full scan.

        Args:
            ids: The passage ids to fetch.

        Yields:
            The found passages in sorted id order; unknown ids are skipped.
        """
        ids = sorted(set(ids))
        if not ids:
            return
        store = self._load().docs_store()
        for doc_id in ids:
            try:
                doc = store.get(doc_id)
            except KeyError:
                continue
            if doc is not None:
                yield Doc(str(doc.doc_id), text=doc.text)

    def splits(self) -> list[str]:
        """List the supported query splits.

        Returns:
            ``train``, ``dev/small``, ``trec-dl-2019`` and ``trec-dl-2020``.
        """
        return list(self.SPLITS)

    def queries(self, split: str) -> list[Query]:
        """Return the queries of a split.

        Args:
            split: One of :attr:`SPLITS`.

        Returns:
            The split's queries.
        """
        return [Query(str(query.query_id), query.text) for query in self._load(split).queries_iter()]

    def qrels(self, split: str) -> Qrels:
        """Return the judgments of a split.

        Args:
            split: One of :attr:`SPLITS`.

        Returns:
            Judgments as ``{qid: {doc_id: grade}}``, with the dataset's own grades.
        """
        qrels: Qrels = {}
        for judgment in self._load(split).qrels_iter():
            qrels.setdefault(str(judgment.query_id), {})[str(judgment.doc_id)] = judgment.relevance
        return qrels

    def count(self) -> int | None:
        """Return the number of passages, as reported by ir_datasets.

        Returns:
            The passage count.
        """
        return self._load().docs_count()

    def describe(self) -> dict[str, Any]:
        """Describe the dataset for the run manifest.

        Returns:
            The ir_datasets ``dataset`` name and the installed ``ir_datasets`` version.
        """
        return {"dataset": self.DATASET, "ir_datasets": version("ir_datasets")}
