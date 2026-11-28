"""Read the two Reuters newswire collections.

oldreuters:PATH  Reuters-21578 (1987): the reut2-*.sgm files of Distribution 1.0.
newreuters:PATH  Reuters Corpus Volume 1 (RCV1, 1996-97): the daily YYYYMMDD.zip
                 archives of NewsML files, as shipped on the two CDs.

Both are classification corpora without queries. The "topics" split turns
each topic label into a query: the query text is the topic's description and
the documents carrying the label are relevant (grade 1).

Titles never enter the document text. A Doc's text is the story body only;
the headline is the Doc's title and, by default (embed_title=False), it is
written on the card but left out of the embedded text. Topic, place and
industry labels go to Doc.meta only. Queries built from titles or labels
therefore cannot match a document through a copy of themselves.
"""

import html
import re
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from ._io import sha256_file
from .base import Doc, Qrels, Query, Source

TOPICS = "topics"
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class _TopicSource(Source):
    """Shared "topics" split: one query per topic label with enough documents.

    Subclasses set :attr:`kind`, implement :meth:`iter_docs` and
    :meth:`_files`, put each document's topic codes in ``meta["topics"]`` and
    may override :meth:`topic_description` to give codes readable query text.

    Attributes:
        default_max_docs: The default upper bound on a topic's document count
            for it to become a query (None: no bound).
    """

    default_max_docs: int | None = None

    def __init__(self, path: str | Path, *, embed_title: bool = False,
                 topic_min_docs: int = 1, topic_max_docs: int | None = None) -> None:
        """Check the collection directory and the topic size bounds.

        Args:
            path: The collection directory.
            embed_title: Whether headlines go into the embedded text (they
                are always written on the card).
            topic_min_docs: The fewest documents a topic needs to become a query.
            topic_max_docs: The most documents a topic may have to become a
                query; None uses :attr:`default_max_docs`.

        Raises:
            ValueError: If the directory does not exist or the bounds do not
                satisfy ``1 <= min <= max``.
        """
        self.root = Path(path).expanduser().resolve()
        if not self.root.is_dir():
            raise ValueError(f"{self.kind} directory does not exist: {self.root}")
        self.name = f"{self.kind}:{self.root.name}"
        self.embed_title = embed_title
        self.topic_min_docs = topic_min_docs
        self.topic_max_docs = self.default_max_docs if topic_max_docs is None else topic_max_docs
        if topic_min_docs < 1 or (self.topic_max_docs is not None and self.topic_max_docs < topic_min_docs):
            raise ValueError("Topic document bounds must satisfy 1 <= min <= max")
        self._by_topic: dict[str, list[str]] | None = None
        self._digests: dict[str, str] | None = None

    kind: str

    def topic_description(self, code: str) -> str:
        """Return the query text for a topic code.

        Args:
            code: The topic code.

        Returns:
            The code itself; subclasses return a readable description.
        """
        return code

    def _topic_index(self) -> dict[str, list[str]]:
        """Map each topic code to the ids of the documents carrying it.

        The index is built by a full scan on first use and then cached.

        Returns:
            ``{topic code: [doc_id, ...]}`` with ids in source order.
        """
        if self._by_topic is None:
            by_topic: dict[str, list[str]] = {}
            for doc in self.iter_docs():
                for code in doc.meta.get("topics", ()):
                    by_topic.setdefault(code, []).append(doc.doc_id)
            self._by_topic = by_topic
        return self._by_topic

    def topic_counts(self) -> dict[str, int]:
        """Count the documents of every topic.

        Returns:
            ``{topic code: document count}`` sorted by code.
        """
        return {code: len(ids) for code, ids in sorted(self._topic_index().items())}

    def _eligible(self) -> list[str]:
        """List the topics whose document count is within the configured bounds.

        Returns:
            The eligible topic codes, sorted.
        """
        high = self.topic_max_docs
        return [
            code for code, ids in sorted(self._topic_index().items())
            if len(ids) >= self.topic_min_docs and (high is None or len(ids) <= high)
        ]

    def splits(self) -> list[str]:
        """List the query splits.

        Returns:
            The single split ``topics``.
        """
        return [TOPICS]

    def _check(self, split: str) -> None:
        """Reject any split other than ``topics``.

        Args:
            split: The requested split.

        Raises:
            ValueError: If the split is not ``topics``.
        """
        if split != TOPICS:
            raise ValueError(f"Unknown {self.kind} split {split!r}; available: {TOPICS}")

    def queries(self, split: str) -> list[Query]:
        """Return one query per eligible topic.

        Args:
            split: Must be ``topics``.

        Returns:
            Queries whose id is the topic code and whose text is its description.
        """
        self._check(split)
        return [Query(code, self.topic_description(code)) for code in self._eligible()]

    def qrels(self, split: str) -> Qrels:
        """Return each eligible topic's documents as relevant.

        Args:
            split: Must be ``topics``.

        Returns:
            Judgments as ``{topic code: {doc_id: 1}}``.
        """
        self._check(split)
        index = self._topic_index()
        return {code: dict.fromkeys(index[code], 1) for code in self._eligible()}

    def _files(self) -> list[Path]:
        """List the collection files; implemented by each subclass.

        Returns:
            The files to read, in reading order.
        """
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        """Describe the collection for the run manifest.

        Returns:
            ``root``, the SHA-256 ``files`` digests (by file name),
            ``embed_title``, a note on what the text holds and, once the topic
            index has been built, ``topics_split`` statistics.
        """
        if self._digests is None:
            self._digests = {path.name: sha256_file(path) for path in self._files()}
        described = {
            "root": str(self.root), "files": self._digests, "embed_title": self.embed_title,
            "text": "story body only; title on the card, labels in metadata",
        }
        if self._by_topic is not None:
            described["topics_split"] = {
                "min_docs": self.topic_min_docs, "max_docs": self.topic_max_docs,
                "queries": len(self._eligible()), "labelled_topics": len(self._by_topic),
            }
        return described


# --------------------------------------------------------------------------
# Reuters-21578

# Expansions of the opaque Reuters-21578 category names, used as query text.
# Names not listed are used with hyphens replaced by spaces.
OLD_TOPIC_TEXT = {
    "acq": "mergers and acquisitions", "earn": "earnings and earnings forecasts",
    "money-fx": "money foreign exchange", "money-supply": "money supply",
    "interest": "interest rates", "crude": "crude oil", "nat-gas": "natural gas",
    "veg-oil": "vegetable oil", "pet-chem": "petrochemicals", "ship": "shipping",
    "jobs": "employment", "bop": "balance of payments", "gnp": "gross national product",
    "cpi": "consumer price index", "wpi": "wholesale price index",
    "ipi": "industrial production index", "dlr": "us dollar",
    "f-cattle": "feeder cattle", "l-cattle": "live cattle",
}
OLD_LISTS = ("topics", "places", "people", "orgs", "exchanges", "companies")


def _clean(text: str) -> str:
    """Unescape HTML entities and remove control characters.

    Args:
        text: Raw SGML text.

    Returns:
        The cleaned text (whitespace is left as is).
    """
    return CONTROL.sub("", html.unescape(text))


def _paragraphs(text: str) -> str:
    """Reflow a Reuters-21578 story body into paragraphs.

    The SGML bodies are hard-wrapped, and a new paragraph starts with an
    indented line. The trailing "Reuter" sign-off is removed.

    Args:
        text: The raw ``<BODY>`` text.

    Returns:
        Paragraphs separated by blank lines, each on a single line.
    """
    text = _clean(text).strip()
    text = re.sub(r"(?:\s*\bReuter\b)+\s*$", "", text, flags=re.IGNORECASE)
    paragraphs = re.split(r"\n[ \t]+(?=\S)", text)
    return "\n\n".join(" ".join(part.split()) for part in paragraphs if part.strip())


def _element(block: str, tag: str) -> str | None:
    """Extract the inner text of the first ``<tag>...</tag>`` in an SGML block.

    Args:
        block: The SGML text to search.
        tag: The element name, such as ``TITLE``.

    Returns:
        The raw inner text, or None if the element is absent.
    """
    match = re.search(rf"<{tag}>(.*?)</{tag}>", block, re.S)
    return match.group(1) if match else None


class OldReutersSource(_TopicSource):
    """Reuters-21578: 21,578 stories from 1987 in 22 SGML files.

    Document IDs are NEWID. The 1,798 TYPE="BRIEF" stories have a headline
    and no body; they are skipped, since their only text is the title. The
    737 TYPE="UNPROC" stories have no tagged title or body; their raw text is
    the body. LEWISSPLIT and CGISPLIT are kept in Doc.meta.
    """

    kind = "oldreuters"

    def _files(self) -> list[Path]:
        """List the SGML files.

        Returns:
            The ``reut2-*.sgm`` files, sorted.

        Raises:
            ValueError: If there are none.
        """
        files = sorted(self.root.glob("reut2-*.sgm"))
        if not files:
            raise ValueError(f"No reut2-*.sgm files in {self.root}")
        return files

    def topic_description(self, code: str) -> str:
        """Return the query text for a Reuters-21578 category.

        Args:
            code: The category name, such as ``money-fx``.

        Returns:
            Its expansion from :data:`OLD_TOPIC_TEXT`, or the name with hyphens as spaces.
        """
        return OLD_TOPIC_TEXT.get(code, code.replace("-", " "))

    def iter_docs(self) -> Iterator[Doc]:
        """Yield every story that has a body, file by file.

        Yields:
            A text Doc per story (see :meth:`_doc`).
        """
        for path in self._files():
            data = path.read_text(encoding="latin-1")
            for match in re.finditer(r"<REUTERS([^>]*)>(.*?)</REUTERS>", data, re.S):
                if (doc := self._doc(match.group(1), match.group(2))) is not None:
                    yield doc

    def _doc(self, attributes: str, block: str) -> Doc | None:
        """Build a Doc from one ``<REUTERS>`` record.

        Args:
            attributes: The attribute text of the ``<REUTERS ...>`` tag
                (NEWID, OLDID, TOPICS, LEWISSPLIT, CGISPLIT).
            block: The record's inner SGML.

        Returns:
            A Doc with the reflowed body as text, the headline as title and,
            in meta, the label lists (``topics``, ``places``, ``people``,
            ``orgs``, ``exchanges``, ``companies``), date, dateline, split
            attributes and text type; or None if the story has no body.
        """
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', attributes))
        text = re.search(r"<TEXT([^>]*)>(.*?)</TEXT>", block, re.S)
        text_type = dict(re.findall(r'(\w+)="([^"]*)"', text.group(1))).get("TYPE", "NORM") if text else "NORM"
        inner = text.group(2) if text else ""
        title = _element(inner, "TITLE")
        body = _element(inner, "BODY")
        if text_type == "UNPROC":
            body = inner
        body = _paragraphs(body or "")
        if not body:
            return None
        meta = {
            name.lower(): [_clean(item).strip() for item in re.findall(r"<D>(.*?)</D>", _element(block, name.upper()) or "")]
            for name in OLD_LISTS
        }
        meta.update({
            "date": _clean(_element(block, "DATE") or "").strip(),
            "dateline": " ".join(_clean(_element(inner, "DATELINE") or "").split()),
            "lewis_split": attrs.get("LEWISSPLIT"), "cgi_split": attrs.get("CGISPLIT"),
            "has_topics": attrs.get("TOPICS"), "old_id": attrs.get("OLDID"), "text_type": text_type,
        })
        title = " ".join(_clean(title).split()) if title else None
        return Doc(attrs["NEWID"], text=body, title=title or None, meta=meta, embed_title=self.embed_title)

    def count(self) -> int:
        """Count the stories that have a body (a full scan).

        Returns:
            The document count.
        """
        return sum(1 for _ in self.iter_docs())


# --------------------------------------------------------------------------
# RCV1

DAY_ZIP = re.compile(r"\d{8}\.zip")
MEMBER = re.compile(r"(\d+)newsML\.xml")
CODE_CLASSES = {"bip:topics:1.0": "topics", "bip:countries:1.0": "countries", "bip:industries:1.0": "industries"}


def _text(element: ElementTree.Element | None) -> str:
    """Return the whitespace-normalised text content of an XML element.

    Args:
        element: The element, or None.

    Returns:
        All text inside the element joined with single spaces, or an empty
        string for None.
    """
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


class NewReutersSource(_TopicSource):
    """RCV1: 806,791 English stories (1996-08-20 to 1997-08-19), one zip per day.

    Only the YYYYMMDD.zip archives are read; codes.zip, dtds.zip and loose
    copies (such as tmp/) are ignored. Document IDs are the NewsML itemid.
    The title is the <headline>; the country-prefixed <title> is kept in
    Doc.meta. Topic descriptions come from topic_codes.txt when present.

    The topics split leaves out labels on more than 50,000 documents by
    default (the four top-level codes and a few large ones), whose qrels
    would cover a large share of the corpus; pass topic_max_docs to change it.
    """

    kind = "newreuters"
    default_max_docs = 50_000

    def __init__(self, path: str | Path, **options: Any) -> None:
        """Set up the topic source; topic descriptions are loaded lazily.

        Args:
            path: The RCV1 directory with the daily zip archives.
            **options: ``embed_title``, ``topic_min_docs`` and ``topic_max_docs``,
                as for :class:`_TopicSource`.
        """
        super().__init__(path, **options)
        self._descriptions: dict[str, str] | None = None

    def _files(self) -> list[Path]:
        """List the daily archives.

        Returns:
            The ``YYYYMMDD.zip`` files directly in the root, sorted by date.

        Raises:
            ValueError: If there are none.
        """
        files = sorted(path for path in self.root.iterdir() if DAY_ZIP.fullmatch(path.name))
        if not files:
            raise ValueError(f"No YYYYMMDD.zip archives in {self.root}")
        return files

    def topic_description(self, code: str) -> str:
        """Return the query text for an RCV1 topic code.

        Descriptions are read from the tab-separated ``topic_codes.txt`` in
        the root on first use (lines starting with ``;`` are comments).

        Args:
            code: The topic code, such as ``GCRIM``.

        Returns:
            The lower-cased description, or the code itself if unknown.
        """
        if self._descriptions is None:
            self._descriptions = {}
            table = self.root / "topic_codes.txt"
            if table.is_file():
                for line in table.read_text(encoding="latin-1").splitlines():
                    if line.startswith(";") or "\t" not in line:
                        continue
                    key, description = line.split("\t", 1)
                    self._descriptions[key.strip()] = description.strip().lower()
        return self._descriptions.get(code, code)

    @staticmethod
    def _members(archive: zipfile.ZipFile) -> list[tuple[int, str]]:
        """List the NewsML files of a daily archive.

        Args:
            archive: An open daily zip archive.

        Returns:
            ``(itemid, member name)`` pairs sorted by itemid.
        """
        return sorted(
            (int(match.group(1)), name) for name in archive.namelist()
            if (match := MEMBER.fullmatch(Path(name).name))
        )

    def _iter(self, wanted: set[str] | None = None) -> Iterator[Doc]:
        """Yield stories from all archives in date and itemid order.

        Args:
            wanted: If given, only these item ids are parsed; the rest are
                skipped by member name without reading them.

        Yields:
            A Doc per story with a body (see :meth:`_doc`).
        """
        for path in self._files():
            with zipfile.ZipFile(path) as archive:
                for item_id, name in self._members(archive):
                    if wanted is not None and str(item_id) not in wanted:
                        continue
                    if (doc := self._doc(archive.read(name))) is not None:
                        yield doc

    def iter_docs(self) -> Iterator[Doc]:
        """Yield every story.

        Yields:
            A text Doc per story with a body.
        """
        yield from self._iter()

    def get_docs(self, ids: Iterable[str]) -> Iterator[Doc]:
        """Yield the stories with the given ids, parsing only those files.

        Args:
            ids: The item ids to fetch.

        Yields:
            The found stories in archive order.
        """
        # Member names carry the itemid, so only the wanted files are parsed.
        wanted = set(ids)
        if wanted:
            yield from self._iter(wanted)

    def _doc(self, data: bytes) -> Doc | None:
        """Build a Doc from one NewsML file.

        Args:
            data: The raw XML bytes.

        Returns:
            A Doc whose text is the ``<p>`` paragraphs separated by blank
            lines, whose title is the headline (or the original title) and
            whose meta holds the ``topics``, ``countries`` and ``industries``
            codes, ``date``, ``original_title``, ``dateline`` and ``byline``;
            or None if the story has no body text.
        """
        root = ElementTree.fromstring(data)
        body = "\n\n".join(text for paragraph in root.iterfind("text/p") if (text := _text(paragraph)))
        if not body:
            return None
        meta = {"topics": [], "countries": [], "industries": []}
        for codes in root.iterfind("metadata/codes"):
            if (field := CODE_CLASSES.get(codes.get("class", ""))) is not None:
                meta[field].extend(code.get("code") for code in codes.iterfind("code") if code.get("code"))
        meta.update({
            "date": root.get("date"), "original_title": _text(root.find("title")),
            "dateline": _text(root.find("dateline")), "byline": _text(root.find("byline")),
        })
        title = _text(root.find("headline")) or meta["original_title"]
        return Doc(root.get("itemid"), text=body, title=title or None, meta=meta, embed_title=self.embed_title)
