"""
tests/test_parser.py - Unit Tests for Document Text Extraction

Tests PDF, DOCX, and Scanned/Empty document handling.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import parser


class TestParser(unittest.TestCase):

    def setUp(self):
        self.samples_dir = os.path.join(os.path.dirname(__file__), "..", "samples")

    def test_extract_text_from_valid_pdf(self):
        """Valid text-based PDF should extract candidate details."""
        pdf_path = os.path.join(self.samples_dir, "sample_resume_david.pdf")
        if os.path.exists(pdf_path):
            text = parser.extract_text(pdf_path)
            self.assertIn("David Miller", text)
            self.assertIn("Machine Learning", text)
            self.assertGreater(len(text), 100)

    def test_extract_text_from_valid_docx(self):
        """Valid Word DOCX should extract text from paragraphs and tables."""
        docx_path = os.path.join(self.samples_dir, "sample_resume_sarah.docx")
        if os.path.exists(docx_path):
            text = parser.extract_text(docx_path)
            self.assertIn("Sarah Connor", text)
            self.assertIn("Kubernetes", text)
            self.assertGreater(len(text), 100)

    def test_scanned_or_empty_pdf_detection(self):
        """Empty or image-only PDF should raise ScannedOrEmptyPDFError."""
        scanned_path = os.path.join(self.samples_dir, "scanned_image_resume.pdf")
        if os.path.exists(scanned_path):
            with self.assertRaises(parser.ScannedOrEmptyPDFError):
                parser.extract_text(scanned_path)

    def test_clean_text_utility(self):
        """clean_text should strip excessive whitespace and preserve structure."""
        raw = "Line 1\r\n\r\n\r\nLine 2   with   spaces\r\n"
        cleaned = parser.clean_text(raw)
        self.assertNotIn("\r", cleaned)
        self.assertIn("Line 1\n\nLine 2   with   spaces", cleaned)


if __name__ == "__main__":
    unittest.main()
