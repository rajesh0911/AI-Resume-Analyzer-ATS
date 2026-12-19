"""
tests/test_db.py - Unit Tests for SQLite Database Storage

Tests CRUD operations, saving analysis, retrieving history, and JSON serialization.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import db


class TestDatabase(unittest.TestCase):

    def setUp(self):
        # Use an isolated test database file
        self.test_db_path = os.path.join(os.path.dirname(__file__), "test_resume_ats.db")
        if os.path.exists(self.test_db_path):
            os.remove(self.test_db_path)
        db.init_db(self.test_db_path)

    def tearDown(self):
        if os.path.exists(self.test_db_path):
            try:
                os.remove(self.test_db_path)
            except Exception:
                pass

    def test_save_and_retrieve_analysis(self):
        """Test inserting a record and reading it back."""
        ats_breakdown = {
            "total_score": 88.5,
            "breakdown": {
                "keyword_match": {"score": 85.0},
                "skills_coverage": {"score": 90.0},
                "formatting": {"score": 100.0},
                "quantified_impact": {"score": 80.0}
            },
            "matched_keywords": ["python", "docker"],
            "missing_keywords": ["kubernetes"]
        }
        parsed_resume = {"name": "Alice Developer", "skills": ["python", "docker"]}
        feedback = {"top_5_fixes": ["Add Kubernetes experience"]}

        rec_id = db.save_analysis(
            candidate_name="Alice Developer",
            email="alice@example.com",
            file_name="resume.pdf",
            job_title="Software Engineer",
            job_description="Looking for Python and Docker",
            ats_breakdown=ats_breakdown,
            parsed_resume=parsed_resume,
            llm_feedback=feedback,
            db_path=self.test_db_path
        )

        self.assertIsInstance(rec_id, int)

        # Retrieve record by ID
        record = db.get_analysis_by_id(rec_id, db_path=self.test_db_path)
        self.assertIsNotNone(record)
        self.assertEqual(record["candidate_name"], "Alice Developer")
        self.assertEqual(record["ats_score"], 88.5)
        self.assertIn("python", record["matched_keywords"])

        # Retrieve all records
        all_recs = db.get_all_analyses(db_path=self.test_db_path)
        self.assertEqual(len(all_recs), 1)

        # Delete record
        deleted = db.delete_analysis(rec_id, db_path=self.test_db_path)
        self.assertTrue(deleted)
        self.assertIsNone(db.get_analysis_by_id(rec_id, db_path=self.test_db_path))


if __name__ == "__main__":
    unittest.main()
