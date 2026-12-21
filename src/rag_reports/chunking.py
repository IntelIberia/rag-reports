"""Split pages into chunks by paragraph, with some overlap."""

import re
from dataclasses import dataclass
from typing import Iterable, List

from .ingest import Page

_PARAGRAPHS = re.compile(r"\n\s*\n")
_SENTENCES = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    doc: str
    page: int
    text: str

    @property
    def ref(self) -> str:
        return f"{self.doc}:{self.page}"


def _pieces(text: str, max_chars: int) -> List[str]:
    """Split long paragraphs at sentence boundaries, then at the character limit."""
    out = []
    for para in _PARAGRAPHS.split(text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) <= max_chars:
            out.append(para)
            continue
        buf = ""
        for sent in _SENTENCES.split(para):
            if len(sent) > max_chars and buf:
                out.append(buf)
                buf = ""
            while len(sent) > max_chars:
                out.append(sent[:max_chars])
                sent = sent[max_chars:]
            if buf and len(buf) + 1 + len(sent) > max_chars:
                out.append(buf)
                buf = sent
            else:
                buf = f"{buf} {sent}".strip()
        if buf:
            out.append(buf)
    return out


def chunk_page(page: Page, max_chars: int = 1200, overlap: int = 200) -> List[Chunk]:
    if max_chars <= 0 or overlap < 0:
        raise ValueError("max_chars must be positive and overlap must be non-negative")
    chunks: List[Chunk] = []
    current: List[str] = []
    size = 0
    for piece in _pieces(page.text, max_chars):
        if current and size + 2 + len(piece) > max_chars:
            chunks.append(Chunk(page.doc, page.page, "\n\n".join(current)))
            # Carry the last paragraphs over, up to `overlap` characters.
            tail, tail_size = [], 0
            budget = min(overlap, max_chars - len(piece) - 2)
            for prev in reversed(current):
                added = len(prev) + (2 if tail else 0)
                if tail_size + added > budget:
                    break
                tail.insert(0, prev)
                tail_size += added
            current, size = tail, tail_size
        size += len(piece) + (2 if current else 0)
        current.append(piece)
    if current:
        chunks.append(Chunk(page.doc, page.page, "\n\n".join(current)))
    return chunks


def chunk_pages(pages: Iterable[Page], max_chars: int = 1200, overlap: int = 200) -> List[Chunk]:
    out = []
    for p in pages:
        out.extend(chunk_page(p, max_chars, overlap))
    return out
