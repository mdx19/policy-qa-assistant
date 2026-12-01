"""Split loaded pages into overlapping chunks. Each chunk stays on one PDF page."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.document_loader import Document, Page, load_corpus

CHUNK_SIZE = 800   # maximum characters per chunk
OVERLAP = 150      # characters shared between neighbouring chunks


@dataclass
class Chunk:
    chunk_id: str        # unique, e.g. "StarHealth_Assure_..._V022223-p006-01"
    doc: str             # exact PDF file name
    page: int            # PDF page number, counting from 1
    text: str
    insurer: str
    product: str
    edition: int | None
    filed_fy: str | None


def _find_break(text: str, start: int, end: int) -> int:
    """Move the cut back to a space or line break in the last 20% of the window, if one exists."""
    window_start = start + int((end - start) * 0.8)
    space = text.rfind(" ", window_start, end)
    newline = text.rfind("\n", window_start, end)
    idx = max(space, newline)
    return idx if idx > window_start else end


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Cut one page's text into overlapping pieces of at most `size` characters."""
    pieces: list[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + size, n)
        if end < n:
            end = _find_break(text, start, end)

        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)

        if end >= n:
            break

        next_start = end - overlap
        if next_start <= start:  # guarantees progress, even with tiny windows
            next_start = end
        start = next_start

    return pieces


def chunk_document(doc: Document) -> list[Chunk]:
    """Create chunks for every page of one document, keeping its metadata."""
    stem = Path(doc.name).stem
    chunks: list[Chunk] = []

    for page in doc.pages:
        for i, piece in enumerate(chunk_text(page.text), start=1):
            chunks.append(
                Chunk(
                    chunk_id=f"{stem}-p{page.page:03d}-{i:02d}",
                    doc=doc.name,
                    page=page.page,
                    text=piece,
                    insurer=doc.insurer,
                    product=doc.product,
                    edition=doc.edition,
                    filed_fy=doc.filed_fy,
                )
            )
    return chunks


def chunk_corpus(docs: list[Document]) -> list[Chunk]:
    """Chunk every document in the corpus into one flat list."""
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc))
    return chunks


if __name__ == "__main__":
    docs = load_corpus(Path("corpus"))
    chunks = chunk_corpus(docs)

    counts = Counter(c.doc for c in chunks)
    for name, count in counts.items():
        print(f"{name[:60]:60} chunks={count}")

    longest = max(len(c.text) for c in chunks)
    print(f"\nTotal chunks: {len(chunks)}")
    print(f"Longest chunk: {longest} characters (limit is {CHUNK_SIZE})")
    print(f"Chunk IDs unique: {len({c.chunk_id for c in chunks}) == len(chunks)}")