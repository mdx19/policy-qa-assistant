"""Load the policy corpus: read text files, split them into pages, attach metadata."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

# A line like "--- page 12 ---" marks the start of a new PDF page.
PAGE_MARKER = re.compile(r"^--- page (\d+) ---[ \t]*$", re.MULTILINE)
# "_v1_" or "_v2_" in a file name marks the edition.
EDITION_PATTERN = re.compile(r"_v(\d+)_")
# A UIN ends in V + 6 digits; the last four digits are the financial year (e.g. 2223 = 2022-23).
UIN_PATTERN = re.compile(r"V\d{2}(\d{4})$")
# A joined-letter character (fi, fl, ffi, ffl) followed by a space and a lowercase letter:
# a word broken in two by PDF extraction.
SPLIT_LIGATURE = re.compile("([\ufb01-\ufb04]) (?=[a-z])")


@dataclass
class Page:
    doc: str      # exact PDF file name, e.g. "StarHealth_....pdf"
    page: int     # PDF page number, counting from 1
    text: str     # cleaned text of this page


@dataclass
class Document:
    name: str                  # exact PDF file name in corpus/pdf/
    insurer: str
    product: str
    edition: int | None        # 1 or 2 when the file name says so, otherwise None
    filed_fy: str | None       # financial year from the UIN, e.g. "2022-23"
    pages: list[Page] = field(default_factory=list)


def clean_text(raw: str) -> str:
    """Normalize line endings, ligatures and trailing spaces so matching works reliably."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # One PDF extracts the joined letters "fi" and "fl" with a stray space after them, so
    # "Modification" arrives as "Modifi cation". Remove that space to make the word whole again.
    text = SPLIT_LIGATURE.sub(r"\1", text)
    # NFKC turns ligatures such as "ﬁ" into plain letters. It leaves ₹ and Hindi text unchanged.
    text = unicodedata.normalize("NFKC", text)
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def parse_filename(stem: str) -> tuple[str, str, int | None, str | None]:
    """Return (insurer, product, edition, filed_fy) from a file name without extension."""
    parts = stem.split("_")
    insurer = parts[0]
    product = parts[1] if len(parts) > 1 else stem

    edition_match = EDITION_PATTERN.search(stem)
    edition = int(edition_match.group(1)) if edition_match else None

    uin_match = UIN_PATTERN.search(parts[-1])
    fy = None
    if uin_match:
        digits = uin_match.group(1)  # e.g. "2223"
        fy = f"20{digits[:2]}-{digits[2:]}"  # e.g. "2022-23"

    return insurer, product, edition, fy


def split_pages(doc_name: str, text: str) -> list[Page]:
    """Split the raw text at page markers and check that the page numbers run 1, 2, 3, ..."""
    # re.split with a capture group returns: [before_first_marker, "1", body1, "2", body2, ...]
    parts = PAGE_MARKER.split(text)

    if parts[0].strip():
        raise ValueError(f"{doc_name}: text found before the first page marker")

    pages: list[Page] = []
    for i in range(1, len(parts), 2):
        page_no = int(parts[i])
        body = parts[i + 1]
        expected = len(pages) + 1
        if page_no != expected:
            raise ValueError(f"{doc_name}: expected page {expected}, found page {page_no}")
        pages.append(Page(doc=doc_name, page=page_no, text=clean_text(body)))

    if not pages:
        raise ValueError(f"{doc_name}: no page markers found")
    return pages


def load_document(text_path: Path, pdf_dir: Path) -> Document:
    """Load one text file and check that its matching PDF exists."""
    pdf_name = text_path.stem + ".pdf"
    if not (pdf_dir / pdf_name).exists():
        raise FileNotFoundError(f"No matching PDF for {text_path.name} in {pdf_dir}")

    try:
        raw = text_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{text_path.name} is not valid UTF-8: {exc}") from exc

    insurer, product, edition, filed_fy = parse_filename(text_path.stem)
    pages = split_pages(pdf_name, raw)
    return Document(
        name=pdf_name,
        insurer=insurer,
        product=product,
        edition=edition,
        filed_fy=filed_fy,
        pages=pages,
    )


def load_corpus(corpus_dir: Path) -> list[Document]:
    """Load every text file in corpus/text and match it to corpus/pdf."""
    text_dir = corpus_dir / "text"
    pdf_dir = corpus_dir / "pdf"
    if not text_dir.is_dir() or not pdf_dir.is_dir():
        raise FileNotFoundError(f"Expected {text_dir} and {pdf_dir} to exist")

    text_files = sorted(text_dir.glob("*.txt"))
    if not text_files:
        raise FileNotFoundError(f"No .txt files found in {text_dir}")

    return [load_document(path, pdf_dir) for path in text_files]


if __name__ == "__main__":
    # Quick check: prints one summary line per document.
    docs = load_corpus(Path("corpus"))
    for doc in docs:
        print(
            f"{doc.name[:60]:60} edition={doc.edition} "
            f"filed={doc.filed_fy} pages={len(doc.pages)}"
        )