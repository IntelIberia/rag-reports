"""Read PDF, Markdown and TXT files into pages."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List

SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class Page:
    doc: str   # path relative to the folder that was indexed
    page: int  # 1-based; Markdown files are a single page
    text: str


def _pdf_pages(path: Path) -> Iterator[str]:
    from pypdf import PdfReader

    for page in PdfReader(str(path)).pages:
        yield page.extract_text() or ""


def read_file(path: Path, name: str) -> List[Page]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return [Page(name, i, t) for i, t in enumerate(_pdf_pages(path), start=1) if t.strip()]
    text = path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".txt" and "\f" in text:
        # Text exported from a PDF (pdftotext) keeps the page breaks as \f.
        return [Page(name, i, t) for i, t in enumerate(text.split("\f"), start=1) if t.strip()]
    return [Page(name, 1, text)] if text.strip() else []


def has_pypdf() -> bool:
    try:
        import pypdf  # noqa: F401
    except ImportError:
        return False
    return True


def iter_files(root: Path) -> Iterator[Path]:
    if root.is_file():
        if root.suffix.lower() in SUPPORTED:
            yield root
        return
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED and not any(part.startswith(".") for part in p.relative_to(root).parts):
            yield p


def load(root) -> List[Page]:
    """Return every page of every supported file under `root`."""
    root = Path(root)
    base = root.parent if root.is_file() else root
    pdf_ok = has_pypdf()
    pages: List[Page] = []
    for path in iter_files(root):
        name = path.relative_to(base).as_posix()
        if path.suffix.lower() == ".pdf" and not pdf_ok:
            print(f"warning: pypdf is not installed, skipping {name}", file=sys.stderr)
            continue
        try:
            pages.extend(read_file(path, name))
        except Exception as e:  # a broken PDF shouldn't stop the whole run
            print(f"warning: could not read {name}: {e}", file=sys.stderr)
    return pages
