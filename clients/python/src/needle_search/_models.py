from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional


@dataclass(frozen=True)
class Hit:
    """One search result: a chunk of a document, with optional surrounding context."""

    document: str
    chunk: str
    ordinal: int
    score: float
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)
    context: Optional[str] = None
    ranks: Optional[Dict[str, int]] = None

    @property
    def content(self) -> str:
        """The text to read: the context when it was asked for, else the chunk itself."""
        return self.context if self.context is not None else self.text

    @classmethod
    def _from(cls, d: Mapping[str, Any]) -> "Hit":
        return cls(document=d["document"], chunk=d["chunk"], ordinal=d["ordinal"], score=d["score"],
                   text=d["text"], metadata=dict(d.get("metadata") or {}), context=d.get("context"),
                   ranks=d.get("ranks"))


@dataclass(frozen=True)
class Stage:
    """One pipeline stage of a search, from ``explain=True``."""

    name: str
    ms: float
    results: int


@dataclass(frozen=True)
class SearchResult:
    hits: List[Hit]
    trace: Optional[List[Stage]] = None

    def __iter__(self):
        return iter(self.hits)

    def __len__(self) -> int:
        return len(self.hits)

    @classmethod
    def _from(cls, d: Mapping[str, Any]) -> "SearchResult":
        trace = d.get("trace")
        return cls(hits=[Hit._from(h) for h in d["hits"]],
                   trace=None if trace is None else [Stage(s["name"], s["ms"], s["results"]) for s in trace])


@dataclass(frozen=True)
class Health:
    status: str
    version: str
    documents: int
    chunks: int
    semantic: bool
    embedder: Optional[str]
    links: bool
    writable: bool
    rerank: bool
    rewrite: bool
    deep: bool

    @classmethod
    def _from(cls, d: Mapping[str, Any]) -> "Health":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class DocumentText:
    """A whole document, joined without the repetition chunking adds."""

    id: str
    text: str
    chunks: int
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Context:
    """Text around each hit: ``Context("neighbours", neighbours=2)`` or ``Context("section", max_chars=2000)``.

    A plain string (``"neighbours"``, ``"section"``) does the same with the defaults.
    """

    mode: str = "neighbours"
    neighbours: Optional[int] = None
    max_chars: Optional[int] = None

    def _json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"mode": self.mode}
        if self.neighbours is not None:
            out["neighbours"] = self.neighbours
        if self.max_chars is not None:
            out["max_chars"] = self.max_chars
        return out
