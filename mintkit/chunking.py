"""Chunker registry, rule-based segmenter, token-span mapper, and packers.

Every chunker produces contiguous token spans over the single tokenisation of
Prepared.preimage: structural chunkers only choose where the cuts go.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import unicodedata
from bisect import bisect_left
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from . import _ref

if TYPE_CHECKING:
    from .models import ModelSpec

# A unit before token mapping: (char_start, char_end, kind, section_path, attach_next, new_section).
CharSpan = tuple[int, int, str, tuple[str, ...], bool, bool]

SPLITTER_VERSION = "sent-rule/v1"
CHUNKER_NAMES = ("fixed", "sent", "para", "heading")
TITLE_MODES = ("merge", "own", "none")
OVERLAP_UNITS = ("unit", "tok")
PARA_STYLES = ("auto", "blank_line", "layout", "none")

# Common English/academic abbreviations guarded against sentence splits.
_ABBREVIATIONS = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "rev", "gen", "col",
    "lt", "sgt", "capt", "cmdr", "adm", "gov", "sen", "rep", "pres", "hon",
    "vs", "v", "etc", "eg", "ie", "al", "cf", "ed", "eds", "fig", "figs",
    "eq", "eqs", "sec", "secs", "ch", "pp", "p", "vol", "vols", "no", "nos",
    "art", "ref", "refs", "approx", "est", "dept", "univ", "inc", "corp",
    "ltd", "co", "llc", "plc", "bros", "assn", "intl", "natl",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri",
    "sat", "sun", "ft", "in", "lb", "lbs", "oz", "km", "cm", "mm", "kg",
    "mg", "ml", "sq", "hr", "hrs", "min", "mins", "mt", "ave", "blvd", "rd",
    "ln", "ct", "pl", "ste", "apt", "bldg",
})

_BLOCK_SPLIT_RE = re.compile(r"(?:\r?\n[ \t]*\r?\n|\f)+")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z].*)$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•◦▪+]|\d{1,3}[.)]|[a-zA-Z][.)])\s+")
_CODE_SIGNALS_RE = re.compile(r"(?:\{|\}|;|==|!=|<=|>=|->|::|//|/\*|\(\s*\))")
_TRAIL_PUNCT = frozenset(".!?:;,…。！？")

# Matches candidate sentence terminators:
#   Group 1: CJK terminator [。！？] + optional closing quotes/brackets + optional whitespace
#   Group 2: Latin/general terminator (... or [.!?…]) + optional closing quotes/brackets + required whitespace
_SENT_CANDIDATE_RE = re.compile(
    r"(?P<cjk>[。！？][」』】）》\"'”’)\]]*[ \t]*)"
    r"|(?P<latin>(?:\.{3}|[.!?…])[\"”'’)\]}»›]*)(?P<ws>\s+)"
)
_OPEN_QUOTES = frozenset("\"'“‘([«‹¿¡「『【（《")
_DOTTED_ACRONYM_RE = re.compile(r"(?:^|[\s(\[\"“'‘])(?:[A-Za-z]\.){2,}$")
_INITIAL_RE = re.compile(r"(?:^|[\s(\[\"“'‘])[A-Za-z]\.$")
_NUMBERED_LINE_PREFIX_RE = re.compile(r"(?:^|\n)[ \t]*\d{1,3}\.$")


@dataclass(frozen=True)
class Chunker:
    """Resolved chunker specification with deterministic canonical JSON and label.

    Attributes:
        name: ``fixed`` (token windows), ``sent`` (packs sentences), ``para``
            (packs paragraphs, splitting long ones into sentences) or
            ``heading`` (like para, but never packs across a section heading).
        max_tokens: The body token budget per chunk.
        overlap: Overlap between consecutive chunks: tokens for fixed, else
            units (sentences/blocks) or tokens depending on ``overlap_unit``.
        overlap_unit: ``unit`` or ``tok``; fixed chunkers always use ``tok``.
        title: How the title before the body is chunked: ``merge`` (treated as
            body text), ``own`` (separate title chunks) or ``none`` (left out).
        min_tokens: Structural chunkers merge or rebalance chunks below this size.
        para_style: How paragraphs are found: ``blank_line``, ``layout``
            (pdftotext's hard-wrapped lines), ``none`` (the whole text is one
            block) or ``auto`` (layout for PDFs, else blank_line).
    """

    name: str
    max_tokens: int
    overlap: int = 0
    overlap_unit: str = "unit"
    title: str = "merge"
    min_tokens: int = 0
    para_style: str = "auto"

    def __post_init__(self) -> None:
        """Validate the spec: known name, positive limits, and options allowed for this chunker."""
        if self.name not in CHUNKER_NAMES:
            raise ValueError(f"Unknown chunker {self.name!r}; expected one of {', '.join(CHUNKER_NAMES)}")
        if not isinstance(self.max_tokens, int) or self.max_tokens < 1:
            raise ValueError(f"Chunker max_tokens must be >= 1, got {self.max_tokens!r}")
        if not isinstance(self.overlap, int) or self.overlap < 0:
            raise ValueError(f"Chunker overlap must be >= 0, got {self.overlap!r}")
        if self.title not in TITLE_MODES:
            raise ValueError(f"Chunker title must be one of {', '.join(TITLE_MODES)}, got {self.title!r}")
        if self.name == "fixed":
            if self.overlap_unit != "tok":
                raise ValueError("fixed chunker only supports overlap_unit='tok'")
            if self.overlap >= self.max_tokens:
                raise ValueError(f"fixed overlap ({self.overlap}) must be < max_tokens ({self.max_tokens})")
            if self.min_tokens != 0:
                raise ValueError("fixed chunker does not support min_tokens")
            if self.para_style != "auto":
                raise ValueError("fixed chunker does not support para_style")
        else:
            if self.overlap_unit not in OVERLAP_UNITS:
                raise ValueError(f"overlap_unit must be one of {', '.join(OVERLAP_UNITS)}, got {self.overlap_unit!r}")
            if self.overlap_unit == "tok" and self.overlap >= self.max_tokens:
                raise ValueError(f"token overlap ({self.overlap}) must be < max_tokens ({self.max_tokens})")
            if not isinstance(self.min_tokens, int) or not 0 <= self.min_tokens <= self.max_tokens:
                raise ValueError(f"min_tokens must be in [0, {self.max_tokens}], got {self.min_tokens!r}")
            if self.para_style not in PARA_STYLES:
                raise ValueError(f"para_style must be one of {', '.join(PARA_STYLES)}, got {self.para_style!r}")

    @property
    def is_structural(self) -> bool:
        """True for the sentence, paragraph and heading chunkers."""
        return self.name != "fixed"

    @property
    def is_plain_fixed(self) -> bool:
        """True for fixed windows without overlap and with the title merged (the reference behaviour)."""
        return self.name == "fixed" and self.overlap == 0 and self.title == "merge"

    def is_default_for(self, default_limit: int) -> bool:
        """True if this chunker is exactly the default fixed:<model limit>, which keeps legacy paths and labels."""
        return self.is_plain_fixed and self.max_tokens == default_limit

    @property
    def splitter_version(self) -> str | None:
        """The sentence-rule version for structural chunkers, None for fixed."""
        return SPLITTER_VERSION if self.is_structural else None

    @property
    def canonical(self) -> dict:
        """The canonical dict that identifies this chunker; its hash names the outputs."""
        if self.name == "fixed":
            return {
                "name": self.name,
                "version": 1,
                "max_tokens": self.max_tokens,
                "overlap": self.overlap,
                "title": self.title,
            }
        return {
            "name": self.name,
            "version": 1,
            "max_tokens": self.max_tokens,
            "overlap": self.overlap,
            "overlap_unit": self.overlap_unit,
            "title": self.title,
            "min_tokens": self.min_tokens,
            "para_style": self.para_style,
            "splitter_version": SPLITTER_VERSION,
        }

    @property
    def sha256(self) -> str:
        """SHA-256 of the canonical JSON."""
        encoded = json.dumps(self.canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @property
    def label(self) -> str:
        """Directory-safe label: name, token limit and six hex digits of the canonical hash."""
        return f"{self.name}{self.max_tokens}-{self.sha256[:6]}"

    @property
    def spec(self) -> str:
        """The spec string with default options omitted, as accepted by parse_chunker."""
        parts = [f"{self.name}:{self.max_tokens}"]
        if self.overlap:
            parts.append(f"overlap={self.overlap}")
        if self.is_structural and self.overlap_unit != "unit":
            parts.append(f"overlap_unit={self.overlap_unit}")
        if self.title != "merge":
            parts.append(f"title={self.title}")
        if self.min_tokens:
            parts.append(f"min_tokens={self.min_tokens}")
        if self.para_style != "auto":
            parts.append(f"para_style={self.para_style}")
        return ",".join(parts)


@dataclass(frozen=True)
class PlannedChunks(_ref.ChunkPlan):
    """ChunkPlan carrying chunker provenance and planning statistics.

    Attributes:
        chunker_spec: The spec of the chunker that made the plan.
        stride: The token step between fixed windows with overlap (0 otherwise).
        chunker_canonical: The chunker's canonical dict.
        chunker_sha256: Its SHA-256.
        splitter_version: The sentence-splitter version for structural chunkers.
        fallbacks: How often units had to be split further because they
            exceeded the budget (``para_to_sent``, ``block_to_lines``, ``sent_to_fixed``).
        boundary_shifts: How many unit boundaries fell inside a token and were
            moved to the next token boundary.
    """

    chunker_spec: str = ""
    stride: int = 0
    chunker_canonical: dict | None = None
    chunker_sha256: str = ""
    splitter_version: str | None = None
    fallbacks: dict[str, int] = field(default_factory=dict)
    boundary_shifts: int = 0

    @property
    def spec(self) -> str:
        """The chunker spec that produced this plan (falls back to the reference fixed:N)."""
        return self.chunker_spec or super().spec


def parse_chunker(spec: str) -> Chunker:
    """Parse a single chunker spec like 'para:480,min_tokens=32,overlap=1'.

    The form is ``<name>:<max_tokens>`` followed by optional
    ``,key=value`` options: ``overlap``, ``overlap_unit`` and ``title`` for
    every chunker, plus ``min_tokens`` and ``para_style`` for structural ones.

    Args:
        spec: The chunker spec.

    Returns:
        The validated Chunker.

    Raises:
        ValueError: For an unknown name, a missing or non-positive limit, an
            unknown, repeated or malformed option, or an invalid combination.
    """
    name, separator, rest = spec.partition(":")
    if not separator or name not in CHUNKER_NAMES:
        raise ValueError(f"Unsupported chunker spec {spec!r}")
    parts = rest.split(",")
    raw_limit = parts[0]
    if not raw_limit.isdecimal() or int(raw_limit) < 1:
        raise ValueError(f"Chunker {spec!r} requires a positive integer token limit after ':'")
    max_tokens = int(raw_limit)

    if name == "fixed":
        allowed = {"overlap": int, "overlap_unit": str, "title": str}
        kwargs: dict = {"overlap": 0, "overlap_unit": "tok", "title": "merge"}
    else:
        allowed = {
            "overlap": int, "overlap_unit": str, "title": str,
            "min_tokens": int, "para_style": str,
        }
        kwargs = {
            "overlap": 0, "overlap_unit": "unit", "title": "merge",
            "min_tokens": 0, "para_style": "auto",
        }

    seen = set()
    for assignment in parts[1:]:
        key, equals, value = assignment.partition("=")
        if not equals or key not in allowed or key in seen:
            raise ValueError(f"Invalid parameter {assignment!r} in chunker spec {spec!r}")
        seen.add(key)
        try:
            kwargs[key] = allowed[key](value)
        except ValueError as exc:
            raise ValueError(f"Invalid value {value!r} for {key!r} in {spec!r}") from exc
    return Chunker(name=name, max_tokens=max_tokens, **kwargs)


def parse_chunkers(specs: list[str]) -> list[Chunker]:
    """Parse a list of chunker specs, keeping one chunker per distinct canonical form.

    Args:
        specs: The ``--chunkers`` specs.

    Returns:
        The chunkers in first-seen order.
    """
    chunkers: dict[str, Chunker] = {}
    for spec in specs:
        chunker = parse_chunker(spec)
        chunkers[chunker.label] = chunker
    return list(chunkers.values())


def model_body_limit(model: Any, spec: ModelSpec | None = None) -> int:
    """Compute the most body tokens one chunk may have for a model.

    The sequence limit is the model's ``max_seq_length``, else its
    tokenizer's ``model_max_length`` (if plausible), else the spec's
    ``max_tokens``, else 512. The special tokens the tokenizer adds and the
    spec's document prefix are subtracted.

    Args:
        model: The loaded model (or any object with ``tokenizer`` and
            ``max_seq_length`` attributes).
        spec: The model spec, for its document prefix and context length.

    Returns:
        The body token limit.

    Raises:
        ValueError: If no room is left for a body token.
    """
    tokenizer = getattr(model, "tokenizer", None)
    max_seq = getattr(model, "max_seq_length", None)
    if not max_seq and tokenizer is not None:
        tok_max = getattr(tokenizer, "model_max_length", None)
        if tok_max and tok_max < 1_000_000:
            max_seq = tok_max
    if not max_seq:
        max_seq = getattr(spec, "max_tokens", None) or 512

    special = 2
    prefix_tokens = 0
    if tokenizer is not None:
        try:
            inner = tokenizer("x", add_special_tokens=False)["input_ids"]
            full = tokenizer("x")["input_ids"]
            if inner and len(full) >= len(inner):
                special = len(full) - len(inner)
        except Exception:
            special = 2
        doc_prefix = getattr(spec, "doc_prefix", "") if spec is not None else ""
        if doc_prefix:
            try:
                prefix_tokens = len(tokenizer(doc_prefix.rstrip(), add_special_tokens=False)["input_ids"])
            except Exception:
                try:
                    prefix_tokens = len(tokenizer.encode(doc_prefix.rstrip(), add_special_tokens=False))
                except Exception:
                    prefix_tokens = 0
    limit = max_seq - special - prefix_tokens
    if limit < 1:
        raise ValueError("Embedding model must have room for at least one body token")
    return limit


# ---------------------------------------------------------------------------
# Rule-based segmenter (extracted_text -> blocks, headings, sentences)
# ---------------------------------------------------------------------------

def resolve_para_style(para_style: str, handler: str) -> str:
    """Resolve ``para_style=auto`` for a document.

    Args:
        para_style: The chunker's para_style.
        handler: The extractor that produced the text (Prepared.handler).

    Returns:
        ``para_style`` unchanged unless it is ``auto``; then ``layout`` for
        pdftotext output and ``blank_line`` otherwise.
    """
    if para_style != "auto":
        return para_style
    if handler == "pdftotext":
        return "layout"
    return "blank_line"


def unwrap_layout_with_map(text: str, base_offset: int = 0) -> tuple[str, list[int]]:
    """Unwrap hard-wrapped pdftotext lines and end-of-line hyphenation while tracking original offsets.

    A newline (with the indentation after it) becomes a single space; a
    hyphen at the end of a line followed by a lower-case letter is removed
    so the word is rejoined. Carriage returns are dropped.

    Args:
        text: The text to unwrap.
        base_offset: Added to every recorded offset.

    Returns:
        ``(unwrapped text, offsets)``, where ``offsets[i]`` is the position in
        the original text (plus ``base_offset``) of unwrapped character ``i``.
    """
    out_chars: list[str] = []
    orig_map: list[int] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "\r":
            i += 1
            continue
        if ch == "-" and i > 0 and text[i - 1].isalpha():
            j = i + 1
            while j < n and text[j] in " \t":
                j += 1
            if j < n and text[j] in "\r\n":
                while j < n and text[j] in "\r\n \t":
                    j += 1
                if j < n and text[j].islower():
                    i = j
                    continue
        if ch == "\n":
            j = i + 1
            while j < n and text[j] in " \t":
                j += 1
            if out_chars and out_chars[-1] != " " and j < n and text[j] != "\n":
                out_chars.append(" ")
                orig_map.append(base_offset + i)
            i = j
            continue
        out_chars.append(ch)
        orig_map.append(base_offset + i)
        i += 1
    return "".join(out_chars), orig_map


def unwrap_layout_text(text: str) -> str:
    """Unwrap a pdftotext block (see :func:`unwrap_layout_with_map`).

    Args:
        text: The block text.

    Returns:
        The unwrapped text, stripped of surrounding whitespace.
    """
    unwrapped, _ = unwrap_layout_with_map(text, 0)
    return unwrapped.strip()


def _is_sentence_starter(ch: str) -> bool:
    """True if ch may begin a sentence: uppercase, digit, opening quote or CJK."""
    return ch.isupper() or ch.isdigit() or ch in _OPEN_QUOTES or _is_cjk(ch)


def _is_cjk(ch: str) -> bool:
    """True for CJK ideographs, kana and Hangul."""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3040 <= code <= 0x30FF
        or 0x3400 <= code <= 0x4DBF
        or 0xAC00 <= code <= 0xD7AF
    )


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Shrink ``[start, end)`` to exclude surrounding whitespace.

    Args:
        text: The text the span refers to.
        start: The span start.
        end: The span end (exclusive).

    Returns:
        The trimmed span, or None if only whitespace was in it.
    """
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _is_guarded_period(text: str, period_pos: int) -> bool:
    """Tell whether a period does not end a sentence.

    Guarded periods are those of list numbers at a line start (``3.``),
    dotted acronyms (``U.S.``), single-letter initials (``J.``) and known
    abbreviations (``Dr.``, ``etc.``, ``Fig.``, ...).

    Args:
        text: The text.
        period_pos: The position of the ``.``.

    Returns:
        True if the period should not split a sentence.
    """
    # Each guard can only match the run of its own characters just before the period plus one
    # boundary character, so search that window (pos/endpos keep ``^`` and ``$`` exact) instead
    # of the whole prefix: scanning from offset 0 for every period made splitting quadratic.
    end = period_pos + 1
    digits = period_pos
    while digits > 0 and (text[digits - 1].isdecimal() or text[digits - 1] in " \t"):
        digits -= 1
    if _NUMBERED_LINE_PREFIX_RE.search(text, max(0, digits - 1), end):
        return True
    letters = period_pos
    while letters > 0 and (text[letters - 1] == "." or _is_ascii_letter(text[letters - 1])):
        letters -= 1
    lo = max(0, letters - 1)
    if _DOTTED_ACRONYM_RE.search(text, lo, end):
        return True
    if _INITIAL_RE.search(text, lo, end):
        return True
    word = period_pos
    while word > 0 and _is_ascii_letter(text[word - 1]):
        word -= 1
    if word < period_pos and text[word:period_pos].lower() in _ABBREVIATIONS:
        return True
    return False


def _is_ascii_letter(char: str) -> bool:
    """Tell whether a character is in ``[A-Za-z]``."""
    return ("a" <= char <= "z") or ("A" <= char <= "Z")


def split_sentences(text: str, base_offset: int = 0) -> list[tuple[int, int]]:
    """Deterministic rule-based sentence splitter (sent-rule/v1).

    A sentence ends at a CJK terminator (``。！？``), or at ``.``, ``!``,
    ``?``, ``…`` or ``...`` (with any closing quotes or brackets) followed
    by whitespace and a sentence starter (upper-case letter, digit, opening
    quote or CJK character). Single periods guarded by
    :func:`_is_guarded_period` do not end a sentence.

    Args:
        text: The text to split.
        base_offset: Added to every returned offset.

    Returns:
        Trimmed ``(start, end)`` character spans, in order; empty for blank text.
    """
    n = len(text)
    if not text or not text.strip():
        return []
    spans: list[tuple[int, int]] = []
    sent_start = 0
    content_end = len(text.rstrip())  # text[cut:].strip() is non-empty exactly when cut < content_end

    for match in _SENT_CANDIDATE_RE.finditer(text):
        if match.group("cjk") is not None:
            cut = match.end()
            if cut < content_end:
                trimmed = _trim_span(text, sent_start, cut)
                if trimmed is not None:
                    spans.append((base_offset + trimmed[0], base_offset + trimmed[1]))
                sent_start = cut
            continue

        latin = match.group("latin")
        ws_end = match.end()
        if ws_end >= n:
            continue
        next_ch = text[ws_end]
        if not _is_sentence_starter(next_ch):
            continue

        # Apply abbreviation / initial / list-number guards to single periods.
        if latin.startswith(".") and not latin.startswith("..."):
            if _is_guarded_period(text, match.start()):
                continue

        cut = match.start("ws")
        trimmed = _trim_span(text, sent_start, cut)
        if trimmed is not None:
            spans.append((base_offset + trimmed[0], base_offset + trimmed[1]))
        sent_start = ws_end

    tail = _trim_span(text, sent_start, n)
    if tail is not None:
        spans.append((base_offset + tail[0], base_offset + tail[1]))
    return spans


def _split_sentences_mapped(text: str, base_offset: int, *, layout: bool) -> list[tuple[int, int]]:
    """Split sentences, first unwrapping pdftotext lines in layout mode and mapping spans back to the original.

    Args:
        text: The text to split.
        base_offset: Added to every returned offset.
        layout: Unwrap hard-wrapped lines before splitting.

    Returns:
        ``(start, end)`` spans in the original (wrapped) text.
    """
    if not layout:
        return split_sentences(text, base_offset)
    unwrapped, orig_map = unwrap_layout_with_map(text, base_offset)
    if not orig_map:
        return []
    raw_spans = split_sentences(unwrapped, 0)
    mapped: list[tuple[int, int]] = []
    for start, end in raw_spans:
        orig_start = orig_map[start]
        orig_end = orig_map[end - 1] + 1
        if orig_start < orig_end:
            mapped.append((orig_start, orig_end))
    return mapped


@dataclass(frozen=True)
class _TextUnit:
    """A segmented block (body, heading or list) as a character span in the segmentation source.

    Attributes:
        start: The block's first character.
        end: The position after its last character.
        kind: ``body``, ``heading`` or ``list``.
        section_path: The titles of the enclosing headings, outermost first.
        attach_next: Keep this unit with the next one (set for headings).
        new_section: This unit starts a section (a heading).
    """
    start: int
    end: int
    kind: str  # "body", "heading", "list"
    section_path: tuple[str, ...]
    attach_next: bool = False
    new_section: bool = False


def _line_spans(text: str, base_offset: int) -> list[tuple[int, int, str]]:
    """List the non-blank lines of a text.

    Args:
        text: The text.
        base_offset: Added to every offset.

    Returns:
        ``(start, end, stripped line)`` per non-blank line, with offsets of
        the stripped line.
    """
    lines: list[tuple[int, int, str]] = []
    pos = 0
    for raw in text.splitlines(keepends=True):
        trimmed = _trim_span(raw, 0, len(raw))
        if trimmed is not None:
            s, e = trimmed
            lines.append((base_offset + pos + s, base_offset + pos + e, raw[s:e]))
        pos += len(raw)
    return lines


def _is_list_or_code_block(lines: list[tuple[int, int, str]]) -> bool:
    """Guess whether a block is a list, table or code rather than prose.

    Blocks with fewer than three lines never are. Otherwise a block counts
    if at least half its lines are list items or contain tabs, if it has
    two or more code-like lines and mostly short lines, if at least 60% of
    five or more lines are short (at most 8 words), or if every line is short
    and at most 60 characters.

    Args:
        lines: The block's lines from :func:`_line_spans`.

    Returns:
        True for a list, table or code block.
    """
    if len(lines) < 3:
        return False
    texts = [item[2] for item in lines]
    short_lines = sum(len(line.split()) <= 8 for line in texts)
    list_prefixed = sum(bool(_LIST_ITEM_RE.match(line)) for line in texts)
    code_lines = sum(bool(_CODE_SIGNALS_RE.search(line)) for line in texts)
    tab_lines = sum("\t" in line for line in texts)
    total = len(texts)
    if list_prefixed * 2 >= total:
        return True
    if tab_lines * 2 >= total:
        return True
    if code_lines >= 2 and short_lines * 2 >= total:
        return True
    if total >= 5 and short_lines * 5 >= total * 3:
        return True
    if short_lines == total and all(len(line) <= 60 for line in texts):
        return True
    return False


def _is_all_caps_heading(line: str) -> bool:
    """Tell whether a line looks like an ALL-CAPS heading.

    Args:
        line: A stripped line.

    Returns:
        True for 1-8 words, at most 80 characters, no final punctuation and
        at least three letters, all upper-case.
    """
    words = line.split()
    if not 1 <= len(words) <= 8 or len(line) > 80:
        return False
    if line[-1] in _TRAIL_PUNCT:
        return False
    letters = [ch for ch in line if ch.isalpha()]
    return len(letters) >= 3 and all(ch.isupper() for ch in letters)


def _is_mldr_heading(line: str) -> bool:
    """Tell whether a line looks like a flattened Wikipedia heading (as in MLDR text).

    Args:
        line: A stripped line (the first of a block).

    Returns:
        True for 1-8 words, at most 80 characters, no final punctuation, not
        a list item or code-like, and containing a letter.
    """
    words = line.split()
    if not 1 <= len(words) <= 8 or len(line) > 80:
        return False
    if line[-1] in _TRAIL_PUNCT:
        return False
    if _LIST_ITEM_RE.match(line):
        return False
    if _CODE_SIGNALS_RE.search(line) or "=" in line:
        return False
    if "(" in line and ")" in line and not line[0].isupper():
        return False
    return any(ch.isalpha() for ch in line)


def _detect_explicit_heading(line: str, *, allow_caps: bool) -> tuple[int, str] | None:
    """Recognise a heading line.

    Recognised: markdown headings (``## Title``, level = number of ``#``),
    numbered headings (``2.1 Methods``, level = number of components) and,
    if allowed, ALL-CAPS headings (level 1).

    Args:
        line: A stripped line.
        allow_caps: Also accept ALL-CAPS headings.

    Returns:
        ``(level, title)``, or None if the line is not a heading.
    """
    md = _MD_HEADING_RE.match(line)
    if md:
        return len(md.group(1)), md.group(2).strip()
    num = _NUMBERED_HEADING_RE.match(line)
    if num and len(line.split()) <= 12 and len(line) <= 100 and line[-1] not in _TRAIL_PUNCT:
        level = min(6, num.group(1).count(".") + 1)
        return level, line.strip()
    if allow_caps and _is_all_caps_heading(line):
        return 1, line.strip()
    return None


def _push_heading(stack: list[tuple[int, str]], level: int, title: str) -> tuple[str, ...]:
    """Enter a new section.

    Args:
        stack: The open ``(level, title)`` headings, outermost first;
            modified in place (headings at the same or a deeper level are closed).
        level: The new heading's level.
        title: Its title.

    Returns:
        The new section path (the titles on the stack).
    """
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, title))
    return tuple(item[1] for item in stack)


def segment_blocks(text: str, *, para_style: str = "blank_line", section_aware: bool = False) -> list[_TextUnit]:
    """Segment extracted_text into ordered structural units with character spans and section paths.

    Blocks are separated by blank lines or form feeds. A one-line block that
    is a heading becomes a heading unit; a multi-line block becomes a list
    unit (blank_line style only), a heading unit followed by the rest of the
    block, or a body unit. In blank_line style a short first line followed by
    a longer or punctuated paragraph is also taken as a heading (MLDR's
    flattened Wikipedia sections). ALL-CAPS headings are only recognised in
    layout style or when section-aware.

    Args:
        text: The extracted text.
        para_style: ``blank_line``, ``layout`` or ``none`` (the whole text is
            one body unit).
        section_aware: Recognise ALL-CAPS headings (used by the heading chunker).

    Returns:
        The units in text order.
    """
    if not text or not text.strip():
        return []
    if para_style == "none":
        trimmed = _trim_span(text, 0, len(text))
        return [_TextUnit(trimmed[0], trimmed[1], "body", ())] if trimmed else []

    raw_blocks: list[tuple[int, int]] = []
    pos = 0
    for sep in _BLOCK_SPLIT_RE.finditer(text):
        trimmed = _trim_span(text, pos, sep.start())
        if trimmed is not None:
            raw_blocks.append(trimmed)
        pos = sep.end()
    tail = _trim_span(text, pos, len(text))
    if tail is not None:
        raw_blocks.append(tail)

    units: list[_TextUnit] = []
    heading_stack: list[tuple[int, str]] = []
    allow_caps = para_style == "layout" or section_aware

    for block_start, block_end in raw_blocks:
        block_text = text[block_start:block_end]
        lines = _line_spans(block_text, block_start)
        if not lines:
            continue

        # Single-line standalone heading block (markdown #, numbered, or ALL-CAPS in PDF/heading mode).
        if len(lines) == 1:
            explicit = _detect_explicit_heading(lines[0][2], allow_caps=allow_caps)
            if explicit is not None:
                level, title = explicit
                path = _push_heading(heading_stack, level, title)
                units.append(_TextUnit(lines[0][0], lines[0][1], "heading", path, attach_next=True, new_section=True))
                continue
            units.append(_TextUnit(block_start, block_end, "body", tuple(t for _, t in heading_stack)))
            continue

        # Multi-line block: check list/table/code before checking heading-plus-paragraph.
        if para_style == "blank_line" and _is_list_or_code_block(lines):
            units.append(_TextUnit(block_start, block_end, "list", tuple(t for _, t in heading_stack)))
            continue

        # First line explicit heading (markdown #, numbered, or ALL-CAPS).
        first_explicit = _detect_explicit_heading(lines[0][2], allow_caps=allow_caps)
        if first_explicit is not None:
            level, title = first_explicit
            path = _push_heading(heading_stack, level, title)
            units.append(_TextUnit(lines[0][0], lines[0][1], "heading", path, attach_next=True, new_section=True))
            rest_start = lines[1][0]
            rest_kind = "list" if (para_style == "blank_line" and _is_list_or_code_block(lines[1:])) else "body"
            units.append(_TextUnit(rest_start, block_end, rest_kind, path))
            continue

        # MLDR / plain-text heading + paragraph inside a blank-line block.
        if para_style == "blank_line" and _is_mldr_heading(lines[0][2]):
            rest_start = lines[1][0]
            rest_text = text[rest_start:block_end]
            if len(rest_text.split()) > len(lines[0][2].split()) or any(p in rest_text for p in ".!?。！？"):
                path = _push_heading(heading_stack, 1, lines[0][2])
                units.append(_TextUnit(lines[0][0], lines[0][1], "heading", path, attach_next=True, new_section=True))
                units.append(_TextUnit(rest_start, block_end, "body", path))
                continue

        units.append(_TextUnit(block_start, block_end, "body", tuple(t for _, t in heading_stack)))

    return units


# ---------------------------------------------------------------------------
# Token-space mapping & greedy packing
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _TokenUnit:
    """A unit mapped onto a contiguous token span, with its kind, section path and attachment flags.

    Attributes:
        token_start: The first token.
        token_end: The token after the last.
        kind: ``body``, ``heading``, ``list`` or ``title``.
        section_path: The enclosing heading titles.
        char_start: The unit's first character in the segmentation source.
        char_end: The position after its last character.
        new_section: The unit starts a section.
        attach_next: Keep the unit with the next one.
    """
    token_start: int
    token_end: int
    kind: str
    section_path: tuple[str, ...]
    char_start: int
    char_end: int
    new_section: bool = False
    attach_next: bool = False

    @property
    def tokens(self) -> int:
        """Number of tokens in the unit."""
        return self.token_end - self.token_start


class _TokenMapper:
    """Map character offsets in seg_source -> preimage -> token indices.

    The preimage is the title followed by the cleaned body text (words of
    the extracted text joined by single spaces), so segmentation offsets in
    the extracted text are first mapped into the preimage and then to the
    token whose start is at or after that position.

    Attributes:
        boundary_shifts: How many unit boundaries fell inside a token.
    """

    def __init__(
        self, text: str, offsets: list[tuple[int, int]], body_start: int, body_positions: list[int],
    ) -> None:
        """Precompute each token's effective start (its first non-space character) in the preimage.

        Args:
            text: The preimage.
            offsets: Each token's ``(start, end)`` character span in the preimage.
            body_start: Where the body begins in the preimage.
            body_positions: For each body character of the preimage, its
                position in the segmentation source.
        """
        self.text = text
        self.offsets = offsets
        self.body_start = body_start
        self.body_positions = body_positions
        self.boundary_shifts = 0

        eff: list[int] = []
        text_len = len(text)
        prev = 0
        for tok_start, tok_end in offsets:
            pos = tok_start
            while pos < tok_end and pos < text_len and text[pos].isspace():
                pos += 1
            value = pos if pos < tok_end else tok_start
            if value < prev:
                value = prev
            eff.append(value)
            prev = value
        self.eff_starts = eff

    def char_to_preimage(self, char_pos: int) -> int:
        """Map a character offset in extracted_text to the matching offset in the preimage.

        Args:
            char_pos: An offset in the segmentation source.

        Returns:
            The offset of the first preimage body character at or after it.
        """
        if not self.body_positions:
            return self.body_start
        return self.body_start + bisect_left(self.body_positions, char_pos)

    def snap_preimage_pos(self, preimage_pos: int, *, record_shift: bool = True) -> int:
        """Return the first token starting at or after a preimage offset, counting a boundary shift if inside a token.

        Args:
            preimage_pos: An offset in the preimage.
            record_shift: Count a boundary shift when the offset falls inside a token.

        Returns:
            The token index.
        """
        idx = bisect_left(self.eff_starts, preimage_pos)
        if record_shift and idx > 0:
            prev_start, prev_end = self.offsets[idx - 1]
            if self.eff_starts[idx - 1] < preimage_pos < prev_end and prev_start < preimage_pos:
                self.boundary_shifts += 1
        return idx

    def partition_spans(
        self,
        spans: list[CharSpan],
        range_start: int,
        range_end: int,
    ) -> list[_TokenUnit]:
        """Convert ordered char-span units into a contiguous token partition of [range_start, range_end).

        Each unit starts at the token at or after its first character and
        ends where the next unit starts (the first unit starts at
        ``range_start`` and the last ends at ``range_end``), so the units
        cover every token exactly once. Units that end up empty are dropped.

        Args:
            spans: The units as ``(char_start, char_end, kind, section_path,
                attach_next, new_section)``, in order.
            range_start: The first token to cover.
            range_end: The token after the last one to cover.

        Returns:
            The token units; a single body unit if ``spans`` is empty or all
            units collapse; empty if the range is empty.
        """
        if range_start >= range_end:
            return []
        if not spans:
            return [_TokenUnit(range_start, range_end, "body", (), 0, 0)]

        starts: list[int] = [range_start]
        prev_tok = range_start
        for char_start, _, _, _, _, _ in spans[1:]:
            p_pos = self.char_to_preimage(char_start)
            tok = self.snap_preimage_pos(p_pos, record_shift=True)
            tok = max(prev_tok, min(range_end, tok))
            starts.append(tok)
            prev_tok = tok

        result: list[_TokenUnit] = []
        carried = False
        for idx, (char_start, char_end, kind, path, attach_next, new_section) in enumerate(spans):
            tok_start = starts[idx]
            tok_end = starts[idx + 1] if idx + 1 < len(spans) else range_end
            if tok_end <= tok_start:
                # If a heading snapped to 0 tokens, carry its new_section flag forward.
                carried = carried or new_section
                continue
            result.append(_TokenUnit(
                tok_start, tok_end, kind, path, char_start, char_end, new_section or carried, attach_next,
            ))
            carried = False

        if not result:
            first = spans[0]
            return [_TokenUnit(range_start, range_end, first[2], first[3], first[0], spans[-1][1], first[5], False)]
        return result

    def char_span_for(self, token_start: int, token_end: int) -> tuple[str, tuple[int, int] | None]:
        """Return the chunk kind (title or body) and its character span in extracted_text, as the reference does.

        Args:
            token_start: The chunk's first token.
            token_end: The token after its last.

        Returns:
            ``("title", None)`` for a chunk entirely within the title,
            otherwise ``("body", span)`` with the chunk's ``(start, end)`` in
            the segmentation source, or None if it cannot be mapped.
        """
        if not self.offsets or not self.body_positions or token_start >= token_end:
            return "body", None
        left, right = self.offsets[token_start][0], self.offsets[token_end - 1][1]
        if right <= self.body_start:
            return "title", None
        first = max(0, left - self.body_start)
        last = right - self.body_start - 1
        if 0 <= first <= last < len(self.body_positions):
            return "body", (self.body_positions[first], self.body_positions[last] + 1)
        return "body", None


def _split_fixed_token_unit(unit: _TokenUnit, limit: int) -> list[_TokenUnit]:
    """Cut an oversized unit into consecutive windows of at most ``limit`` tokens.

    Args:
        unit: The unit to cut.
        limit: The maximum window size.

    Returns:
        The windows; only the first keeps the unit's ``new_section`` flag.
    """
    out: list[_TokenUnit] = []
    for pos in range(unit.token_start, unit.token_end, limit):
        end = min(pos + limit, unit.token_end)
        out.append(_TokenUnit(
            pos, end, unit.kind, unit.section_path, unit.char_start, unit.char_end,
            new_section=(unit.new_section and pos == unit.token_start),
        ))
    return out


def _group_attached(units: list[_TokenUnit]) -> list[tuple[list[_TokenUnit], _TokenUnit]]:
    """Combine each heading (attach_next=True) with the unit immediately following it.

    Args:
        units: The token units in order.

    Returns:
        ``(members, merged)`` per group: the original units and one unit
        spanning them, with the kind and section path of the last member.
    """
    grouped: list[tuple[list[_TokenUnit], _TokenUnit]] = []
    i = 0
    while i < len(units):
        members = [units[i]]
        while members[-1].attach_next and i + 1 < len(units):
            i += 1
            members.append(units[i])
        i += 1
        first, last = members[0], members[-1]
        kind = first.kind if len(members) == 1 else last.kind
        merged = _TokenUnit(
            first.token_start, last.token_end, kind, last.section_path or first.section_path,
            first.char_start, last.char_end, new_section=first.new_section, attach_next=False,
        )
        grouped.append((members, merged))
    return grouped


def _expand_oversized(
    grouped: list[tuple[list[_TokenUnit], _TokenUnit]],
    seg_source: str,
    mapper: _TokenMapper,
    chunker: Chunker,
    layout: bool,
    fallbacks: dict[str, int],
) -> list[_TokenUnit]:
    """Expand any unit longer than chunker.max_tokens down one structural level at a time.

    Paragraph and heading groups are split into sentences (lists into
    lines), keeping a leading heading with the first piece when they fit
    together; anything still too long, and oversized sentences, are cut
    into fixed token windows. Each fallback is counted in ``fallbacks``.

    Args:
        grouped: The groups from :func:`_group_attached`.
        seg_source: The segmentation source text.
        mapper: The token mapper.
        chunker: The chunker (its name and budget).
        layout: Whether sentence splitting should unwrap pdftotext lines.
        fallbacks: Fallback counters, updated in place.

    Returns:
        Units that each fit the budget, in order.
    """
    limit = chunker.max_tokens
    expanded: list[_TokenUnit] = []

    for members, merged in grouped:
        if merged.tokens <= limit:
            expanded.append(merged)
            continue

        # Already sentence-level: fall back directly to fixed token windows.
        if chunker.name == "sent":
            fallbacks["sent_to_fixed"] = fallbacks.get("sent_to_fixed", 0) + 1
            expanded.extend(_split_fixed_token_unit(merged, limit))
            continue

        # Paragraph / heading level: split leading heading (if any) from body, then split body.
        heading_members = [m for m in members[:-1] if m.kind == "heading"]
        body_member = members[-1]
        heading_toks = sum(m.tokens for m in heading_members)

        if body_member.kind == "list":
            fallbacks["block_to_lines"] = fallbacks.get("block_to_lines", 0) + 1
            sub_lines = _line_spans(seg_source[body_member.char_start:body_member.char_end], body_member.char_start)
            raw_subs = [
                (s, e, "list", body_member.section_path, False, False)
                for s, e, _ in sub_lines
            ]
            sub_units = mapper.partition_spans(raw_subs, body_member.token_start, body_member.token_end)
        else:
            fallbacks["para_to_sent"] = fallbacks.get("para_to_sent", 0) + 1
            sent_spans = _split_sentences_mapped(
                seg_source[body_member.char_start:body_member.char_end], body_member.char_start, layout=layout,
            )
            raw_subs = [
                (s, e, body_member.kind, body_member.section_path, False, False)
                for s, e in sent_spans
            ]
            sub_units = mapper.partition_spans(raw_subs, body_member.token_start, body_member.token_end)

        # Keep leading heading attached to the first sub-unit if they fit together in N.
        if heading_members:
            h_start = heading_members[0].token_start
            h_end = heading_members[-1].token_end
            h_unit = _TokenUnit(
                h_start, h_end, "heading", heading_members[-1].section_path,
                heading_members[0].char_start, heading_members[-1].char_end,
                new_section=heading_members[0].new_section,
            )
            if sub_units and heading_toks + sub_units[0].tokens <= limit:
                first_sub = sub_units[0]
                sub_units[0] = _TokenUnit(
                    h_start, first_sub.token_end, first_sub.kind,
                    first_sub.section_path or h_unit.section_path,
                    h_unit.char_start, first_sub.char_end, new_section=h_unit.new_section,
                )
            else:
                if h_unit.tokens <= limit:
                    expanded.append(h_unit)
                else:
                    fallbacks["sent_to_fixed"] = fallbacks.get("sent_to_fixed", 0) + 1
                    expanded.extend(_split_fixed_token_unit(h_unit, limit))
        elif sub_units and merged.new_section:
            first_sub = sub_units[0]
            sub_units[0] = dataclasses.replace(first_sub, new_section=True)

        for sub in sub_units:
            if sub.tokens <= limit:
                expanded.append(sub)
            else:
                fallbacks["sent_to_fixed"] = fallbacks.get("sent_to_fixed", 0) + 1
                expanded.extend(_split_fixed_token_unit(sub, limit))

    return expanded


def _pack_units(units: list[_TokenUnit], chunker: Chunker) -> list[list[_TokenUnit]]:
    """Greedily pack units (each <= max_tokens) with optional overlap and min_tokens merging.

    Without overlap, consecutive units are added to a chunk while they fit;
    then chunks below ``min_tokens`` are merged into the previous chunk or,
    if that would not fit, rebalanced by moving its trailing units over.
    With overlap, each chunk after the first starts with trailing units of
    the previous one (by count or by tokens), using at most half the budget
    and always leaving room for at least one new unit; chunks below
    ``min_tokens`` are then merged into the previous chunk when the union
    fits, or else widened backwards over more of its units (a larger
    overlap). The heading chunker never packs, overlaps or merges across a
    section start.

    Args:
        units: Units that each fit the budget, in order.
        chunker: The chunker (budget, overlap, min_tokens, name).

    Returns:
        The chunks, each a list of consecutive units.
    """
    if not units:
        return []
    limit = chunker.max_tokens
    section_aware = chunker.name == "heading"
    chunks: list[list[_TokenUnit]] = []

    if chunker.overlap == 0:
        i = 0
        while i < len(units):
            end = i + 1
            tok = units[i].tokens
            while end < len(units):
                if section_aware and units[end].new_section:
                    break
                if tok + units[end].tokens <= limit:
                    tok += units[end].tokens
                    end += 1
                else:
                    break
            chunks.append(units[i:end])
            i = end

        # Merge or rebalance leftover chunks below min_tokens when the budget allows.
        if chunker.min_tokens > 0 and len(chunks) >= 2:
            idx = 1
            while idx < len(chunks):
                cur = chunks[idx]
                cur_tok = sum(u.tokens for u in cur)
                if cur_tok < chunker.min_tokens:
                    prev = chunks[idx - 1]
                    prev_tok = sum(u.tokens for u in prev)
                    crosses_section = section_aware and cur[0].new_section
                    if not crosses_section:
                        if prev_tok + cur_tok <= limit:
                            chunks[idx - 1] = prev + cur
                            chunks.pop(idx)
                            continue
                        # Rebalance by shifting whole trailing units from prev into cur when both stay valid.
                        shifted = 0
                        while (
                            len(prev) - shifted > 1
                            and cur_tok < chunker.min_tokens
                            and cur_tok + prev[-(shifted + 1)].tokens <= limit
                            and prev_tok - prev[-(shifted + 1)].tokens >= chunker.min_tokens
                        ):
                            moved_tok = prev[-(shifted + 1)].tokens
                            cur_tok += moved_tok
                            prev_tok -= moved_tok
                            shifted += 1
                        if shifted:
                            chunks[idx - 1] = prev[:-shifted]
                            chunks[idx] = prev[-shifted:] + cur
                idx += 1
        return chunks

    # Structural overlap: next chunk starts with trailing units of previous chunk, bounded by half the budget
    # and leaving room for at least the next new unit so every chunk adds new text.
    half_budget = limit // 2
    ranges: list[tuple[int, int]] = []  # [start, end) unit indices; overlapping chunks share units
    i = 0
    while i < len(units):
        end = i + 1
        tok = units[i].tokens
        while end < len(units):
            if section_aware and units[end].new_section:
                break
            if tok + units[end].tokens <= limit:
                tok += units[end].tokens
                end += 1
            else:
                break
        ranges.append((i, end))
        if end >= len(units):
            break
        if section_aware and units[end].new_section:
            i = end
            continue

        max_ov_tok = min(half_budget, limit - units[end].tokens)
        next_start = end
        ov_tok = 0
        ov_units = 0
        for j in range(end - 1, i, -1):
            cand_tok = ov_tok + units[j].tokens
            if cand_tok > max_ov_tok:
                break
            if chunker.overlap_unit == "unit":
                if ov_units >= chunker.overlap:
                    break
            else:
                if cand_tok > chunker.overlap:
                    break
            ov_tok = cand_tok
            ov_units += 1
            next_start = j
        i = next_start

    # Chunks below min_tokens: merge into the previous chunk when the union fits, else widen the
    # chunk backwards over more of the previous chunk's units (extra overlap; the previous chunk is
    # left whole). Neither crosses a section start; a chunk's only possible section start is its first unit.
    if chunker.min_tokens > 0 and len(ranges) >= 2:
        prefix = [0]
        for unit in units:
            prefix.append(prefix[-1] + unit.tokens)
        span = lambda start, stop: prefix[stop] - prefix[start]  # tokens of units[start:stop]
        idx = 1
        while idx < len(ranges):
            start, end = ranges[idx]
            prev_start, prev_end = ranges[idx - 1]
            if span(start, end) < chunker.min_tokens and not (section_aware and units[start].new_section):
                if span(prev_start, max(prev_end, end)) <= limit:
                    ranges[idx - 1] = (prev_start, max(prev_end, end))
                    ranges.pop(idx)
                    continue
                while (
                    start - 1 > prev_start and span(start, end) < chunker.min_tokens
                    and span(start - 1, end) <= limit
                ):
                    start -= 1
                ranges[idx] = (start, end)
            idx += 1
    return [units[start:end] for start, end in ranges]


def _decode_chunk(tokenizer: Any, token_ids: list[int], start: int, end: int) -> str:
    """Decode a chunk's tokens to text.

    Args:
        tokenizer: The tokenizer.
        token_ids: The document's token ids.
        start: The chunk's first token.
        end: The token after its last.

    Returns:
        The decoded text, without special tokens or tokenization-space cleanup.
    """
    return tokenizer.decode(token_ids[start:end], skip_special_tokens=True, clean_up_tokenization_spaces=False)


def _align_body(preimage: str, extracted: str) -> tuple[int, list[int]] | None:
    """Locate the body in a preimage built from text that was not NFC-normalized.

    ``prepare_card`` NFC-normalizes ``extracted_text`` but builds the
    preimage from the raw text, so for NFD input (common in pdftotext output
    and multilingual corpora) the preimage does not end with the cleaned
    extracted text. NFC never adds or removes whitespace, so the preimage's
    last words are the extracted words before normalization: they are
    matched word by word, and characters inside a word whose length changed
    are mapped proportionally (word starts and ends stay exact).

    Args:
        preimage: The whitespace-collapsed preimage.
        extracted: The NFC extracted text.

    Returns:
        ``(body_start, body_positions)`` as for an exact match, or None if
        the words do not correspond.
    """
    words = list(re.finditer(r"\S+", extracted))
    raw = preimage.split(" ")
    if not words or len(raw) < len(words):
        return None
    raw = raw[len(raw) - len(words):]
    if any(unicodedata.normalize("NFC", r) != w.group() for r, w in zip(raw, words, strict=True)):
        return None
    positions: list[int] = []
    for r, w in zip(raw, words, strict=True):
        if positions:
            positions.append(w.start() - 1)
        size = w.end() - w.start()
        positions.extend(w.start() + min(size - 1, k * size // len(r)) for k in range(len(r)))
    return len(preimage) - len(positions), positions


def plan_with_chunker(
    prepared: _ref.Prepared | str, tokenizer: Any, chunker: Chunker, *, model_limit: int | None = None,
) -> PlannedChunks:
    """Plan chunks for a Prepared document or raw preimage string using any Chunker spec.

    The preimage is tokenized once; every chunk is a contiguous token span of
    that tokenization, so chunkers differ only in where they cut.

    * fixed: windows of ``max_tokens`` with a step of ``max_tokens - overlap``.
    * sent / para / heading: the extracted text is segmented into blocks and
      (for sent) sentences, the units are mapped onto token spans, oversized
      ones are split further, and units are packed greedily up to the budget.

    The title part of the preimage is handled according to ``chunker.title``.

    Args:
        prepared: The Prepared document, or a raw preimage string (then the
            string is also the segmentation source).
        tokenizer: The model's tokenizer; structural chunkers and title modes
            other than merge need a fast tokenizer (for offset mappings).
        chunker: The chunker.
        model_limit: The model's body token limit, if it should be enforced.

    Returns:
        The plan: chunks with text, token spans, kind, section path and
        character span, plus the chunker's provenance and fallback statistics.
        An empty document gives a single empty chunk.

    Raises:
        ValueError: If the chunker exceeds the model limit, there is no
            tokenizer, or a needed fast tokenizer is missing.
    """
    if model_limit is not None and chunker.max_tokens > model_limit:
        raise ValueError(
            f"Chunker {chunker.spec!r} requires {chunker.max_tokens} tokens, exceeding model limit {model_limit}"
        )
    if tokenizer is None:
        raise ValueError("Embedding model did not expose a tokenizer")
    is_fast = getattr(tokenizer, "is_fast", False)
    if (chunker.is_structural or chunker.title != "merge") and not is_fast:
        raise ValueError(f"Chunker {chunker.spec!r} requires a fast tokenizer with offset_mapping")

    text = prepared if isinstance(prepared, str) else prepared.preimage
    extracted = prepared if isinstance(prepared, str) else prepared.extracted_text
    handler = "" if isinstance(prepared, str) else prepared.handler

    original_model_max_length = getattr(tokenizer, "model_max_length", 512)
    tokenizer.model_max_length = max(original_model_max_length, 1_000_000)
    offsets = None
    try:
        if is_fast:
            encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
            token_ids = list(encoded["input_ids"])
            offsets = list(encoded["offset_mapping"])
        else:
            token_ids = list(tokenizer.encode(text, add_special_tokens=False))
    finally:
        tokenizer.model_max_length = original_model_max_length

    if not token_ids:
        empty = [_ref.Chunk("", 0, 0, "body", (), None)]
        return PlannedChunks(
            chunks=empty,
            max_body_tokens=chunker.max_tokens,
            chunker_spec=chunker.spec,
            stride=(chunker.max_tokens - chunker.overlap) if (chunker.name == "fixed" and chunker.overlap) else 0,
            chunker_canonical=chunker.canonical,
            chunker_sha256=chunker.sha256,
            splitter_version=chunker.splitter_version,
            fallbacks={},
            boundary_shifts=0,
        )

    body_start = 0
    body_positions: list[int] = []
    seg_source = extracted
    if offsets is not None:
        body = _ref.clean_embedding_text(extracted)
        aligned = _align_body(text, extracted) if body and not text.endswith(body) else None
        if body and text.endswith(body):
            body_start = len(text) - len(body)
            for word in re.finditer(r"\S+", extracted):
                if body_positions:
                    body_positions.append(word.start() - 1)
                body_positions.extend(range(word.start(), word.end()))
        elif aligned is not None:
            body_start, body_positions = aligned
        else:
            seg_source = text
            body_start = 0
            body_positions = list(range(len(text)))

    mapper = _TokenMapper(text, offsets, body_start, body_positions) if offsets is not None else None
    body_token_start = mapper.snap_preimage_pos(body_start, record_shift=False) if (mapper and body_start > 0) else 0

    title_chunks: list[_ref.Chunk] = []
    if chunker.title == "merge" or body_token_start == 0:
        range_start, range_end = 0, len(token_ids)
    elif chunker.title == "own":
        for pos in range(0, body_token_start, chunker.max_tokens):
            end = min(pos + chunker.max_tokens, body_token_start)
            title_chunks.append(_ref.Chunk(_decode_chunk(tokenizer, token_ids, pos, end), pos, end, "title", (), None))
        range_start, range_end = body_token_start, len(token_ids)
    else:  # title == "none"
        range_start = body_token_start if body_token_start < len(token_ids) else 0
        range_end = len(token_ids)

    fallbacks: dict[str, int] = {}
    body_chunks: list[_ref.Chunk] = []
    stride = 0

    if range_start < range_end:
        if chunker.name == "fixed":
            step = chunker.max_tokens - chunker.overlap
            stride = step if chunker.overlap else 0
            pos = range_start
            while pos < range_end:
                end = min(pos + chunker.max_tokens, range_end)
                decoded = _decode_chunk(tokenizer, token_ids, pos, end)
                kind, span = mapper.char_span_for(pos, end) if mapper is not None else ("body", None)
                body_chunks.append(_ref.Chunk(decoded, pos, end, kind, (), span))
                if end >= range_end:
                    break
                pos += step
        else:
            assert mapper is not None
            style = resolve_para_style(chunker.para_style, handler)
            layout = style == "layout"
            blocks = segment_blocks(seg_source, para_style=style, section_aware=(chunker.name == "heading"))

            if chunker.name == "sent":
                raw_spans: list[tuple[int, int, str, tuple[str, ...], bool, bool]] = []
                for block in blocks:
                    if block.kind == "heading":
                        raw_spans.append((block.start, block.end, "heading", block.section_path, True, block.new_section))
                    elif block.kind == "list":
                        for s, e, _ in _line_spans(seg_source[block.start:block.end], block.start):
                            raw_spans.append((s, e, "list", block.section_path, False, False))
                    else:
                        sents = _split_sentences_mapped(seg_source[block.start:block.end], block.start, layout=layout)
                        for s, e in sents:
                            raw_spans.append((s, e, "body", block.section_path, False, False))
            else:  # para or heading
                raw_spans = [
                    (b.start, b.end, b.kind, b.section_path, b.attach_next, b.new_section)
                    for b in blocks
                ]

            token_units = mapper.partition_spans(raw_spans, range_start, range_end)
            grouped = _group_attached(token_units)
            expanded = _expand_oversized(grouped, seg_source, mapper, chunker, layout, fallbacks)
            packed = _pack_units(expanded, chunker)

            for group in packed:
                start = group[0].token_start
                end = group[-1].token_end
                decoded = _decode_chunk(tokenizer, token_ids, start, end)
                kinds = {u.kind for u in group}
                chunk_kind = next(iter(kinds)) if len(kinds) == 1 else "body"
                section_path = next((u.section_path for u in group if u.section_path), ())
                inferred_kind, span = mapper.char_span_for(start, end)
                if inferred_kind == "title":
                    chunk_kind = "title"
                body_chunks.append(_ref.Chunk(decoded, start, end, chunk_kind, section_path, span))

    chunks = title_chunks + body_chunks
    return PlannedChunks(
        chunks=chunks,
        max_body_tokens=chunker.max_tokens,
        chunker_spec=chunker.spec,
        stride=stride,
        chunker_canonical=chunker.canonical,
        chunker_sha256=chunker.sha256,
        splitter_version=chunker.splitter_version,
        fallbacks=fallbacks,
        boundary_shifts=mapper.boundary_shifts if mapper is not None else 0,
    )
