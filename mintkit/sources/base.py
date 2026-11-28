"""Document and judgment contracts shared by all mintkit sources."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from random import Random
from typing import Any

DEFAULT_SEED = 20260910
# Relevance judgments: {query id: {document id: grade}}; grades above 0 are relevant.
Qrels = dict[str, dict[str, int]]


@dataclass(frozen=True)
class Doc:
    """One source document.

    Attributes:
        doc_id: The document's id, unique within its source.
        text: The document body as a string, for sources that hold text inline.
        path: The file to extract text from, for file sources (such as folder:).
            Exactly one of ``text`` and ``path`` is set.
        title: An optional title supplied by the dataset.
        meta: Free-form source metadata (labels, dates, ...), kept off the card text.
        embed_title: False keeps the title on the card but out of the
            embedded text, for collections whose titles (or labels) also
            serve as queries.
    """
    doc_id: str
    text: str | None = None
    path: Path | None = None
    title: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    # False keeps the title on the card but out of the embedded text, for
    # collections whose titles (or labels) also serve as queries.
    embed_title: bool = True

    def __post_init__(self) -> None:
        """Validate the document.

        Raises:
            ValueError: If the id is empty, or if neither or both of
                ``text`` and ``path`` are given.
        """
        if not self.doc_id:
            raise ValueError("A document must have an ID")
        if (self.text is None) == (self.path is None):
            raise ValueError("A document must have exactly one of text or path")


@dataclass(frozen=True)
class Query:
    """A retrieval query.

    Attributes:
        qid: The query id, as used in the qrels.
        text: The query text to encode.
    """
    qid: str
    text: str


class Source(ABC):
    """A repeatable stream of documents and optional retrieval judgments.

    Subclasses implement :meth:`iter_docs` and :meth:`describe`; sources with
    queries also override :meth:`splits`, :meth:`queries` and :meth:`qrels`.

    Attributes:
        name: A short ``kind:value`` name used in run manifests and card artifact paths.
        document_split: If set, the documents depend on this query split (for
            example MLDR in positives mode) and no other split may be evaluated.
    """

    name: str
    document_split: str | None = None

    @abstractmethod
    def iter_docs(self) -> Iterator[Doc]:
        """Yield every document of the source.

        The order must be the same on every call, since checkpoints and resume
        rely on it.

        Yields:
            The documents in a stable order.
        """
        ...

    def get_docs(self, ids: Iterable[str]) -> Iterator[Doc]:
        """Yield the documents with the given ids.

        The default implementation scans :meth:`iter_docs` and stops once all
        ids are found; sources with an index override it. Unknown ids are
        silently skipped.

        Args:
            ids: The document ids to fetch.

        Yields:
            The matching documents, in source order.
        """
        remaining = set(ids)
        if remaining:
            for doc in self.iter_docs():
                if doc.doc_id in remaining:
                    remaining.remove(doc.doc_id)
                    yield doc
                    if not remaining:
                        break

    def splits(self) -> list[str]:
        """List the query splits this source offers.

        Returns:
            The split names; empty for a document-only source.
        """
        return []

    def queries(self, split: str) -> list[Query]:
        """Return the queries of a split.

        Args:
            split: One of :meth:`splits`.

        Returns:
            The split's queries (empty by default).
        """
        return []

    def qrels(self, split: str) -> Qrels:
        """Return the relevance judgments of a split.

        Args:
            split: One of :meth:`splits`.

        Returns:
            Judgments as ``{qid: {doc_id: grade}}`` (empty by default).
        """
        return {}

    def count(self) -> int | None:
        """Return the number of documents, if it is cheap to know.

        Returns:
            The document count, or None if it would require a full scan.
        """
        return None

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Describe the source's provenance for the run manifest.

        Returns:
            A JSON-serialisable dict, typically with paths, revisions and the
            SHA-256 digests of the files read.
        """
        ...


@dataclass(frozen=True)
class Selection:
    """The documents chosen for a run, with their queries and judgments.

    Attributes:
        iter_docs: A callable returning a fresh iterator over the selected
            documents each time it is called (each model pass re-reads them).
        queries: The queries of the chosen split (or of the qrels sample).
        qrels: The judgments for those queries.
    """
    iter_docs: Callable[[], Iterator[Doc]]
    queries: list[Query]
    qrels: Qrels

    def restrict_qrels(self, doc_ids: set[str]) -> Qrels:
        """Keep only judgments on the given documents.

        Args:
            doc_ids: The ids of the documents that were actually minted.

        Returns:
            The judgments restricted to ``doc_ids``; queries left without any
            judgment are dropped.
        """
        return {
            qid: kept
            for qid, judgments in self.qrels.items()
            if (kept := {doc_id: grade for doc_id, grade in judgments.items() if doc_id in doc_ids})
        }


def reservoir(docs: Iterable[Doc], size: int, rng: Random) -> list[Doc]:
    """Draw a uniform random sample of documents in one pass (reservoir sampling).

    Args:
        docs: The documents to sample from; consumed once.
        size: The sample size. If there are fewer documents, all are returned.
        rng: The random generator, seeded by the caller for reproducibility.

    Returns:
        Up to ``size`` documents, in their original source order. Memory use
        is O(size).
    """
    if size == 0:
        return []
    sampled: list[tuple[int, Doc]] = []
    for position, doc in enumerate(docs):
        if position < size:
            sampled.append((position, doc))
        else:
            slot = rng.randrange(position + 1)
            if slot < size:
                sampled[slot] = (position, doc)
    sampled.sort(key=lambda item: item[0])
    return [doc for _, doc in sampled]


def _nonnegative(raw: str, spec: str) -> int:
    """Parse a nonnegative integer from a sample spec.

    Args:
        raw: The text to parse (ASCII digits only).
        spec: The whole sample spec, used in the error message.

    Returns:
        The parsed integer.

    Raises:
        ValueError: If ``raw`` is not a string of ASCII digits.
    """
    if not raw.isascii() or not raw.isdecimal():
        raise ValueError(f"Expected a nonnegative integer in sample {spec!r}")
    return int(raw)


def _by_ids(source: Source, ids: Iterable[str]) -> Iterator[Doc]:
    """Yield specific documents of a source, failing if any is missing.

    Args:
        source: The source to read.
        ids: The wanted document ids.

    Yields:
        Each found document once.

    Raises:
        ValueError: After the last document, if some ids were not found
            (the message lists up to five of them).
    """
    missing = set(ids)
    for doc in source.get_docs(sorted(missing)):
        if doc.doc_id in missing:
            missing.remove(doc.doc_id)
            yield doc
    if missing:
        example = ", ".join(sorted(missing)[:5])
        raise ValueError(f"{source.name} is missing {len(missing)} requested document IDs: {example}")


def _qrels_sample(
    source: Source, queries: list[Query], qrels: Qrels, spec: str, raw: str, seed: int,
) -> Selection:
    """Build a ``qrels:Q[+D]`` selection: Q judged queries, their relevant documents and D distractors.

    Q queries are drawn at random among those with at least one positive
    judgment. The selected documents are every document judged relevant
    (grade > 0) for a chosen query, followed by D documents drawn uniformly
    from the rest of the corpus. Both draws use ``seed``.

    Args:
        source: The source to read documents from.
        queries: All queries of the split.
        qrels: All judgments of the split.
        spec: The full sample spec, for error messages.
        raw: The part after ``qrels:``, i.e. ``Q`` or ``Q+D``.
        seed: The random seed.

    Returns:
        A Selection with the chosen queries, their full judgments and a lazy
        document iterator (relevant documents first, then distractors).

    Raises:
        ValueError: If fewer than Q queries have positive judgments. When
            iterating: if relevant documents are missing from the source or
            fewer than D distractors exist.
    """
    raw_queries, separator, raw_distractors = raw.partition("+")
    query_count = _nonnegative(raw_queries, spec)
    distractors = _nonnegative(raw_distractors, spec) if separator else 0
    eligible = [query for query in queries if any(grade > 0 for grade in qrels.get(query.qid, {}).values())]
    if query_count > len(eligible):
        raise ValueError(f"{source.name} has only {len(eligible)} queries with positive judgments")
    rng = Random(seed)
    chosen_positions = set(rng.sample(range(len(eligible)), query_count))
    chosen = [query for index, query in enumerate(eligible) if index in chosen_positions]
    chosen_qrels = {query.qid: qrels[query.qid] for query in chosen}
    relevant = {
        doc_id for judgments in chosen_qrels.values() for doc_id, grade in judgments.items()
        if grade > 0
    }

    def iter_docs() -> Iterator[Doc]:
        """Yield the relevant documents, then the sampled distractors."""
        if not distractors:
            yield from _by_ids(source, relevant)
            return
        positives: dict[str, Doc] = {}

        def candidates() -> Iterator[Doc]:
            """Yield non-relevant documents, collecting the relevant ones on the way."""
            for doc in source.iter_docs():
                if doc.doc_id in relevant:
                    positives.setdefault(doc.doc_id, doc)
                else:
                    yield doc

        random_docs = reservoir(candidates(), distractors, Random(seed))
        missing = relevant - positives.keys()
        if missing:
            example = ", ".join(sorted(missing)[:5])
            raise ValueError(f"{source.name} is missing {len(missing)} relevant documents: {example}")
        if len(random_docs) < distractors:
            raise ValueError(f"{source.name} has only {len(random_docs)} available distractors")
        yield from positives.values()
        yield from random_docs

    return Selection(iter_docs, chosen, chosen_qrels)


def select(
    source: Source, sample: str = "all", *, split: str | None = None, seed: int = DEFAULT_SEED,
) -> Selection:
    """Resolve a ``--sample`` spec into the documents, queries and judgments of a run.

    Sample specs:

    * ``all``: every document.
    * ``first:N``: the first N documents in source order.
    * ``random:N``: N documents drawn uniformly (seeded), kept in source order.
    * ``ids:FILE``: the documents whose ids are listed in FILE, one per line.
    * ``qrels:Q[+D]``: Q judged queries, their relevant documents and D
      random distractors (needs a split); see :func:`_qrels_sample`.

    Args:
        source: The source to select from.
        sample: The sample spec.
        split: The query split whose queries and qrels to attach, or None for
            a document-only run.
        seed: The random seed for the ``random`` and ``qrels`` samples.

    Returns:
        The Selection. Its document iterator is lazy; errors about missing
        documents surface while iterating.

    Raises:
        ValueError: For an unknown split, a split that differs from the
            source's ``document_split``, or an invalid sample spec.
    """
    if split is not None:
        available = source.splits()
        if split not in available:
            raise ValueError(f"Unknown split {split!r} for {source.name}; available: {', '.join(available) or 'none'}")
        if source.document_split is not None and split != source.document_split:
            raise ValueError(f"{source.name} documents are from split {source.document_split!r}, not {split!r}")
    queries = source.queries(split) if split is not None else []
    qrels = source.qrels(split) if split is not None else {}
    if sample == "all":
        return Selection(source.iter_docs, queries, qrels)
    kind, separator, raw = sample.partition(":")
    if not separator:
        raise ValueError(f"Invalid sample {sample!r}; use all, first:N, random:N, qrels:Q[+D], or ids:FILE")
    if kind == "first":
        size = _nonnegative(raw, sample)
        return Selection(lambda: islice(source.iter_docs(), size), queries, qrels)
    if kind == "random":
        size = _nonnegative(raw, sample)
        return Selection(lambda: iter(reservoir(source.iter_docs(), size, Random(seed))), queries, qrels)
    if kind == "ids" and raw:
        ids = [value for line in Path(raw).expanduser().read_text(encoding="utf-8").splitlines() if (value := line.strip())]
        return Selection(lambda: _by_ids(source, ids), queries, qrels)
    if kind == "qrels":
        if split is None:
            raise ValueError("qrels sampling requires a query split")
        return _qrels_sample(source, queries, qrels, sample, raw, seed)
    raise ValueError(f"Unknown sample {sample!r}")
