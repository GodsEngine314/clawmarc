"""File readers used by multiple source adapters."""

import csv
import gzip
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .base import Qrels, Query


def sha256_file(path: Path) -> str:
    """Hash a file's contents.

    Args:
        path: The file to read.

    Returns:
        The hex SHA-256 digest of the file.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Stream the JSON objects of a JSONL file, one per non-blank line.

    Args:
        path: A ``.jsonl`` file, or a gzip-compressed one if the name ends in ``.gz``.

    Yields:
        Each line decoded as a dict.

    Raises:
        ValueError: If a line is not valid JSON or not a JSON object; the
            message names the file and line number.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            yield row


def read_queries_tsv(path: Path) -> list[Query]:
    """Read a two-column query file (query id, query text).

    A first row of ``qid``/``query_id`` followed by ``text``/``query`` is
    treated as a header and skipped. Blank rows are ignored.

    Args:
        path: The tab-separated query file.

    Returns:
        The queries in file order.

    Raises:
        ValueError: If a row does not have exactly two columns or has an empty id.
    """
    queries = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            if not queries and tuple(row) in {("qid", "text"), ("query_id", "text"), ("qid", "query"), ("query_id", "query")}:
                continue
            if len(row) != 2 or not row[0]:
                raise ValueError(f"{path}: expected query ID and text in two columns")
            queries.append(Query(*row))
    return queries


def read_qrels_tsv(path: Path) -> Qrels:
    """Read relevance judgments from a tab-separated file.

    Rows are either ``qid, doc_id, grade`` or the four-column TREC form
    ``qid, iteration, doc_id, grade``. A first row starting with
    ``query-id``/``query_id``/``qid`` and ending in ``score``/``relevance``
    is treated as a header. A repeated (qid, doc_id) pair keeps the last grade.

    Args:
        path: The qrels file.

    Returns:
        Judgments as ``{qid: {doc_id: grade}}``.

    Raises:
        ValueError: If a row has an empty id, the wrong number of columns or
            a non-integer grade.
    """
    qrels: Qrels = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row:
                continue
            if not qrels and row[0] in {"query-id", "query_id", "qid"} and row[-1] in {"score", "relevance"}:
                continue
            try:
                qid, doc_id, grade = row if len(row) != 4 else (row[0], row[2], row[3])
                if not qid or not doc_id:
                    raise ValueError("empty ID")
                qrels.setdefault(qid, {})[doc_id] = int(grade)
            except ValueError as exc:
                raise ValueError(f"{path}: expected query ID, document ID, and integer relevance") from exc
    return qrels
