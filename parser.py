"""
parser.py - Document Text Extraction Module

This module extracts plain text from uploaded resume documents (PDF and DOCX).
It specifically handles edge cases such as:
1. Scanned PDFs containing only images (no digital text layer)
2. Empty or corrupted files
3. Extracting text from both standard paragraphs and tables in DOCX files
4. Text normalization and cleaning for downstream LLM & TF-IDF processing
"""

import io
import re
from typing import Union
import pdfplumber
import docx


class ResumeParsingError(Exception):
    """Custom exception raised when a resume cannot be read or parsed."""
    pass


class ScannedOrEmptyPDFError(ResumeParsingError):
    """Raised when a PDF has no extractable text (e.g. scanned image or blank document)."""
    pass


def clean_text(raw_text: str) -> str:
    """
    Cleans and standardizes extracted resume text.
    - Replaces consecutive whitespace with a single space
    - Keeps natural paragraph / line breaks intact
    - Removes non-printable / control characters
    """
    if not raw_text:
        return ""

    # Replace carriage returns with standard linefeeds
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove non-printable control characters (except common whitespace)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Collapse multiple consecutive blank lines into double newlines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace
    return text.strip()


def extract_text_from_pdf(file_source: Union[str, io.BytesIO, bytes]) -> str:
    """
    Extracts text from a PDF file using pdfplumber.

    Args:
        file_source: File path, file-like BytesIO buffer, or raw bytes.

    Returns:
        str: Extracted and cleaned text from the PDF.

    Raises:
        ScannedOrEmptyPDFError: If the PDF contains no extractable text layer.
        ResumeParsingError: If opening or reading the PDF fails.
    """
    # If raw bytes were passed, wrap in BytesIO
    if isinstance(file_source, bytes):
        file_source = io.BytesIO(file_source)

    extracted_pages = []

    try:
        with pdfplumber.open(file_source) as pdf:
            if not pdf.pages:
                raise ScannedOrEmptyPDFError("The PDF document contains 0 pages.")

            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()
                if page_text:
                    extracted_pages.append(page_text.strip())

    except ScannedOrEmptyPDFError:
        raise
    except Exception as exc:
        raise ResumeParsingError(f"Failed to read PDF file: {str(exc)}") from exc

    combined_text = "\n\n".join(extracted_pages).strip()

    # If extracted text is empty or virtually empty (< 40 characters),
    # the PDF is almost certainly a scanned photo or image-only document.
    if len(combined_text) < 40 or not re.search(r"[a-zA-Z0-9]", combined_text):
        raise ScannedOrEmptyPDFError(
            "No extractable text was found in this PDF. "
            "This document appears to be a scanned image or flattened graphic. "
            "Please upload a searchable text-based PDF or DOCX file."
        )

    return clean_text(combined_text)


def extract_text_from_docx(file_source: Union[str, io.BytesIO, bytes]) -> str:
    """
    Extracts text from a Microsoft Word (.docx) document.
    Reads both paragraph blocks and tables to ensure full coverage.

    Args:
        file_source: File path, file-like BytesIO buffer, or raw bytes.

    Returns:
        str: Extracted and cleaned text from the DOCX.

    Raises:
        ResumeParsingError: If the document is empty or cannot be opened.
    """
    if isinstance(file_source, bytes):
        file_source = io.BytesIO(file_source)

    try:
        doc = docx.Document(file_source)
    except Exception as exc:
        raise ResumeParsingError(f"Failed to read DOCX file: {str(exc)}") from exc

    extracted_blocks = []

    # 1. Extract standard paragraphs
    for p in doc.paragraphs:
        line = p.text.strip()
        if line:
            extracted_blocks.append(line)

    # 2. Extract text from tables (resumes often use tables for layouts)
    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                # Remove duplicate repeated text within adjacent merged cells
                unique_cells = []
                for cell_txt in row_cells:
                    if not unique_cells or cell_txt != unique_cells[-1]:
                        unique_cells.append(cell_txt)
                extracted_blocks.append(" | ".join(unique_cells))

    combined_text = "\n".join(extracted_blocks).strip()

    if len(combined_text) < 20:
        raise ResumeParsingError(
            "The DOCX document is empty or does not contain readable resume content."
        )

    return clean_text(combined_text)


def extract_text(uploaded_file) -> str:
    """
    Universal entry point to extract text from an uploaded resume file.
    Accepts Streamlit UploadedFile, file-like buffer, or file path.

    Automatically detects file format based on file name extension.
    """
    # Determine the file name
    file_name = getattr(uploaded_file, "name", "")
    if not file_name and isinstance(uploaded_file, str):
        file_name = uploaded_file

    extension = file_name.split(".")[-1].lower() if "." in file_name else ""

    # Reset stream pointer if it is an IO buffer
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if extension == "pdf":
        return extract_text_from_pdf(uploaded_file)
    elif extension in ("docx", "doc"):
        if extension == "doc":
            # python-docx requires the newer .docx format
            raise ResumeParsingError(
                "Legacy .doc format detected. Please save or convert your resume to .docx or .pdf."
            )
        return extract_text_from_docx(uploaded_file)
    elif extension in ("txt", "text"):
        # Support plain text resumes for testing or quick paste
        raw_bytes = uploaded_file.read() if hasattr(uploaded_file, "read") else uploaded_file
        if isinstance(raw_bytes, bytes):
            text = raw_bytes.decode("utf-8", errors="ignore")
        else:
            text = str(raw_bytes)
        return clean_text(text)
    else:
        raise ResumeParsingError(
            f"Unsupported file format '.{extension}'. Please upload a PDF (.pdf) or Word document (.docx)."
        )
