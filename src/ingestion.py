"""Step 1 of RAG: read a PDF and cut it into small chunks."""

import os
import shutil
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import settings
from src.observability import logger


class TooManyPages(ValueError):
    pass


def load_pdf(pdf_path: str) -> List[Document]:
    """Return one Document per page that has text. Page numbers start at 1."""
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"File not found: {pdf_path}")

    name = os.path.basename(pdf_path)
    try:
        reader = PdfReader(pdf_path)
        if len(reader.pages) > settings.MAX_PAGES:
            raise TooManyPages(f"This PDF has more than {settings.MAX_PAGES} pages.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except TooManyPages:
        raise
    except Exception as exc:  # corrupt, encrypted, not really a PDF, ...
        raise ValueError(f"Could not read this PDF ({type(exc).__name__}).") from exc

    if settings.OCR:
        _ocr_empty_pages(pdf_path, pages)
    _append_tables(pdf_path, pages)

    docs = [
        Document(page_content=text, metadata={"source": name, "page": number})
        for number, text in enumerate(pages, start=1)
        if text
    ]
    if not docs:
        raise ValueError(
            "No text could be extracted. This looks like a scanned PDF (images only) "
            "and OCR could not read it."
        )
    return docs


def _ocr_empty_pages(pdf_path: str, pages: List[str]) -> None:
    """Read scanned pages with Tesseract, if it is installed."""
    empty = [i for i, text in enumerate(pages) if not text][: settings.OCR_MAX_PAGES]
    if not empty or not shutil.which("tesseract"):
        return
    try:
        import pypdfium2
        import pytesseract

        pdf = pypdfium2.PdfDocument(pdf_path)
        try:
            for i in empty:
                image = pdf[i].render(scale=2).to_pil()
                pages[i] = pytesseract.image_to_string(image).strip()
        finally:
            pdf.close()
    except Exception as exc:  # OCR is a bonus: never fail the upload because of it
        logger.warning("OCR failed: %s", type(exc).__name__)


def _append_tables(pdf_path: str, pages: List[str]) -> None:
    """Add each ruled table as "cell | cell" rows, so a value stays next to its labels."""
    try:
        import pdfplumber

        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                for table in page.extract_tables():
                    rows = [" | ".join(" ".join((c or "").split()) for c in row) for row in table]
                    if len(rows) > 1:
                        pages[i] = f"{pages[i]}\n\n" + "\n".join(rows)
    except Exception as exc:
        logger.warning("Table extraction failed: %s", type(exc).__name__)


def split_documents(
    documents: List[Document],
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Document]:
    """Split pages into overlapping chunks. Each chunk keeps its source and page."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(documents)
