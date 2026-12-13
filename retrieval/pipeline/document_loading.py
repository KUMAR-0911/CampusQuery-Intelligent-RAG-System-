"""
document_loading.py — Extract pages from source documents using Docling.

WHY DOCLING?
------------
Docling (by IBM Research) uses deep-learning models to understand document
layouts — headings, tables, columns, reading order — so you get much
cleaner text than basic PDF parsers like PyPDF.

SUPPORTED FORMATS
-----------------
PDF, DOCX, PPTX, XLSX, HTML, Markdown, plain text, and images.

HOW TO USE
----------
    from pipeline.document_loading import DoclingDocumentLoader

    loader = DoclingDocumentLoader()         # create once, reuse many times
    pages  = loader.extract_documents("handbook.pdf")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.documents import Document


class DoclingDocumentLoader:
    """Thin wrapper around Docling's DocumentConverter.

    Create one instance at startup and call `extract_documents()` for each file.
    The converter is heavy to initialise (it loads ML models), so reusing
    the same instance saves a lot of time on the second file onwards.
    """

    def __init__(self) -> None:
        """Import Docling and create the converter.

        Raises ImportError with a clear message if the package is missing.
        """
        print("[document_loading] Initialising Docling converter …")

        try:
            from docling.document_converter import DocumentConverter
        except ImportError as error:
            raise ImportError(
                "The 'docling' package is required for document extraction.\n"
                "Install it with:  pip install docling"
            ) from error

        self._converter = DocumentConverter()
        print("[document_loading] Docling converter is ready.")

    # ── Public method ───────────────────────────────────────────

    def extract_documents(self, file_path: str | Path) -> list[Document]:
        """Export source text as page-scoped Documents when Docling supports it.

        Each page is kept separate before chunking so page numbers survive into
        Qdrant payload metadata. Non-paginated formats fall back to one document.
        """
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Document not found: {path}")

        print(f"[document_loading] Reading '{path.name}'.")
        result = self._converter.convert(str(path))
        document = result.document
        pages = getattr(document, "pages", None)
        page_numbers = sorted(pages) if isinstance(pages, dict) else []

        # Keep the source fields on every page so they pass into each chunk.
        base_metadata: dict[str, Any] = {
            "source": str(path),
            "source_file": path.name,
        }

        page_documents: list[Document] = []
        if page_numbers:
            for page_number in page_numbers:
                try:
                    # Export one page at a time to preserve its page number.
                    page_text = document.export_to_markdown(page_no=page_number).strip()
                except (TypeError, ValueError):
                    page_documents = []
                    break
                if page_text:
                    page_documents.append(Document(
                        page_content=page_text,
                        metadata={**base_metadata, "page_number": int(page_number)},
                    ))
        if page_documents:
            print(
                f"[document_loading] Extracted {len(page_documents)} page(s) "
                f"from '{path.name}'."
            )
            return page_documents

        # Formats without page support are exported as one source document.
        text = document.export_to_markdown().strip()
        if not text:
            raise ValueError(f"Docling extracted no text from '{path.name}'.")
        print(
            f"[document_loading] Extracted {len(text):,} characters "
            f"from '{path.name}'."
        )
        return [Document(page_content=text, metadata=base_metadata)]
