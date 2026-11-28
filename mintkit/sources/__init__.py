"""Registry for sources addressed by kind:value."""

from pathlib import Path
from typing import Any

from .base import Doc, Qrels, Query, Source, select
from .beir import BEIRSource
from .cranfield import CranfieldSource
from .folder import FolderSource
from .mldr import MLDRSource
from .msmarco import MSMarcoSource
from .reuters import NewReutersSource, OldReutersSource

SOURCES: dict[str, type[Source]] = {
    "folder": FolderSource,
    "mldr": MLDRSource,
    "beir": BEIRSource,
    "msmarco": MSMarcoSource,
    "cranfield": CranfieldSource,
    "oldreuters": OldReutersSource,
    "newreuters": NewReutersSource,
}


def load_source(spec: str, **options: Any) -> Source:
    """Instantiate a source from a ``kind:value`` spec.

    The kind selects the class in :data:`SOURCES` and the value is passed as
    its first argument (a path, a language code, ...). For ``beir:NAME``, a
    bare name that is not an existing path is looked up as ``data/beir/NAME``.

    Args:
        spec: The source spec, such as ``folder:./docs``, ``mldr:en`` or ``beir:scifact``.
        **options: Keyword options for the source class (for example ``glob``
            for folders or ``split`` and ``mode`` for MLDR).

    Returns:
        The constructed source.

    Raises:
        ValueError: If the spec has no ``:``, an empty value or an unknown kind.
    """
    kind, separator, value = spec.partition(":")
    if not separator or not value or kind not in SOURCES:
        available = ", ".join(SOURCES)
        raise ValueError(f"Invalid source {spec!r}; expected kind:value with kind in {available}")
    if kind == "beir":
        path = Path(value).expanduser()
        if path.parent == Path(".") and not path.exists():
            value = str(Path("data/beir") / path)
    return SOURCES[kind](value, **options)


__all__ = ["Doc", "Qrels", "Query", "Source", "SOURCES", "load_source", "select"]
