"""Read the Cranfield 1400 collection from its SMART-format files or tarball."""

import re
import tarfile
from collections.abc import Iterator
from pathlib import Path

from ._io import sha256_file
from .base import Doc, Qrels, Query, Source

FILES = ("cran.all.1400", "cran.qry", "cranqrel")
FIELDS = {".T": "title", ".A": "author", ".B": "bib", ".W": "text"}
SPLIT = "test"


def _spaces(text: str) -> str:
    return " ".join(text.split())


def parse_marked(text: str) -> list[dict[str, str]]:
    """Split SMART records (.I id, then .T/.A/.B/.W fields) into dicts."""
    records = []
    for block in re.split(r"(?m)^\.I[ \t]+", text)[1:]:
        lines = block.splitlines()
        record = {"id": lines[0].strip()}
        current, parts = None, []
        for line in lines[1:]:
            if line.strip() in FIELDS:
                if current:
                    record[current] = _spaces(" ".join(parts))
                current, parts = FIELDS[line.strip()], []
            elif current:
                parts.append(line)
        if current:
            record[current] = _spaces(" ".join(parts))
        records.append(record)
    return records


class CranfieldSource(Source):
    """Cranfield 1400: 1400 aeronautics abstracts, 225 queries, graded judgments.

    PATH is a directory holding cran.all.1400, cran.qry and cranqrel, or the
    original cran.tar.gz. Two documents (471, 995) are empty and skipped.

    Judgments use Cleverdon's codes, where 1 is the best grade and 4 the
    weakest. They are converted to 5 - code (1->4 ... 4->1) so that a higher
    grade means more relevant; the -1 rows (one per query) are dropped.
    Queries are numbered 1-225 in file order, which is how cranqrel numbers
    them; cran.qry's own .I numbers have gaps.

    The .W abstract repeats the title at its start. The repeat is removed, so
    the body holds only the abstract and the title is embedded at most once.
    """

    def __init__(self, path: str | Path, *, embed_title: bool = True) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise ValueError(f"Cranfield path does not exist: {self.path}")
        self.name = "cranfield"
        self.embed_title = embed_title
        self._raw: dict[str, str] | None = None
        self._docs: list[Doc] | None = None
        self._qrels: Qrels | None = None
        self.skipped: list[str] = []

    def _files(self) -> dict[str, str]:
        if self._raw is None:
            if self.path.is_dir():
                missing = [name for name in FILES if not (self.path / name).is_file()]
                if missing:
                    raise ValueError(f"{self.path} is missing {', '.join(missing)}")
                self._raw = {name: (self.path / name).read_text(encoding="latin-1") for name in FILES}
            else:
                with tarfile.open(self.path, "r:*") as archive:
                    members = {Path(member.name).name: member for member in archive.getmembers() if member.isfile()}
                    missing = [name for name in FILES if name not in members]
                    if missing:
                        raise ValueError(f"{self.path} is missing {', '.join(missing)}")
                    self._raw = {name: archive.extractfile(members[name]).read().decode("latin-1") for name in FILES}
        return self._raw

    def _load_docs(self) -> list[Doc]:
        if self._docs is None:
            docs, skipped = [], []
            for record in parse_marked(self._files()["cran.all.1400"]):
                doc_id = str(int(record["id"]))
                title, body = record.get("title", ""), record.get("text", "")
                if title and body.startswith(title):
                    body = body[len(title):].strip()
                if not body:
                    skipped.append(doc_id)
                    continue
                meta = {key: record[key] for key in ("author", "bib") if record.get(key)}
                docs.append(Doc(doc_id, text=body, title=title or None, meta=meta, embed_title=self.embed_title))
            self._docs, self.skipped = docs, skipped
        return self._docs

    def iter_docs(self) -> Iterator[Doc]:
        yield from self._load_docs()

    def splits(self) -> list[str]:
        return [SPLIT]

    def _check(self, split: str) -> None:
        if split != SPLIT:
            raise ValueError(f"Unknown Cranfield split {split!r}; available: {SPLIT}")

    def queries(self, split: str) -> list[Query]:
        self._check(split)
        rows = parse_marked(self._files()["cran.qry"])
        return [Query(str(ordinal), row.get("text", "")) for ordinal, row in enumerate(rows, 1)]

    def qrels(self, split: str) -> Qrels:
        self._check(split)
        if self._qrels is None:
            present = {doc.doc_id for doc in self._load_docs()}
            qrels: Qrels = {}
            for line in self._files()["cranqrel"].splitlines():
                fields = line.split()
                if len(fields) < 3:
                    continue
                qid, doc_id, code = str(int(fields[0])), str(int(fields[1])), int(fields[2])
                if 1 <= code <= 4 and doc_id in present:
                    qrels.setdefault(qid, {})[doc_id] = 5 - code
            self._qrels = qrels
        return self._qrels

    def count(self) -> int:
        return len(self._load_docs())

    def describe(self) -> dict:
        self._load_docs()
        files = [self.path] if self.path.is_file() else [self.path / name for name in FILES]
        return {
            "path": str(self.path), "files": {str(path): sha256_file(path) for path in files},
            "skipped_empty": self.skipped, "embed_title": self.embed_title,
            "grades": "5 - Cleverdon code (4 = complete answer ... 1 = minimum interest); -1 rows dropped",
        }
