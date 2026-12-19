"""
tests/test_scorer.py - Unit Tests for ATS Scorer Module

Tests the 4 scoring pillars, weights, keyword extraction, and edge cases.
"""

import unittest
import sys
import os

# Ensure the parent directory is on sys.path so we can import scorer
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scorer import (
    calculate_ats_score,
    calculate_keyword_match,
    calculate_skills_coverage,
    calculate_formatting_score,
    calculate_impact_score,
    extract_skills_from_text,
    extract_top_jd_keywords
)


class TestScorer(unittest.TestCase):

    def setUp(self):
        self.sample_jd = """
        Senior Python Machine Learning Engineer
        We are seeking an experienced Machine Learning Engineer skilled in Python, PyTorch,
        Docker, AWS, and Kubernetes. Experience building scalable REST APIs with FastAPI,
        handling CI/CD pipelines, and deploying LLMs or generative AI applications is required.
        Must have strong background in data structures, algorithms, and microservices.
        """

        self.sample_resume_high_match = """
        Alex Johnson
        alex.johnson@email.com | (555) 123-4567 | San Francisco, CA | github.com/alexj

        PROFESSIONAL SUMMARY
        Senior Software & ML Engineer with 5+ years building distributed AI systems.

        WORK EXPERIENCE
        Senior AI Engineer | TechCorp (2022 - Present)
        - Spearheaded migration of ML inference services to Docker and Kubernetes, reducing latency by 45% and saving $120,000 annually.
        - Architected scalable REST API endpoints using FastAPI and PyTorch, serving over 5,000,000 requests daily.
        - Engineered CI/CD pipelines on AWS, accelerating release cycles by 3x.
        - Deployed generative AI and LLM workflows to production with 99.9% uptime.

        SKILLS
        Python, PyTorch, FastAPI, Docker, Kubernetes, AWS, CI/CD, Machine Learning, Microservices, Algorithms

        EDUCATION
        B.S. in Computer Science | University of California, Berkeley (2018 - 2022)

        PROJECTS
        - Open Source LLM Gateway: Built high-throughput proxy in Python with 2,500+ GitHub stars.
        - Scalable Vector Store: Designed distributed vector index improving search speed by 60%.
        """

        self.sample_resume_low_match = """
        John Smith
        john.smith@culinaryexample.com
        Executive Chef with 10 years experience in French cuisine, restaurant management,
        food safety, menu preparation, catering, and staff leadership.
        """

    def test_weights_sum_to_100(self):
        """Verify the 4 ATS pillars are weighted to 40%, 25%, 15%, 20% summing to 100%."""
        result = calculate_ats_score(self.sample_resume_high_match, self.sample_jd)
        breakdown = result["breakdown"]

        total_weight = (
            breakdown["keyword_match"]["weight"] +
            breakdown["skills_coverage"]["weight"] +
            breakdown["formatting"]["weight"] +
            breakdown["quantified_impact"]["weight"]
        )
        self.assertEqual(total_weight, 100)
        self.assertEqual(breakdown["keyword_match"]["weight"], 40)
        self.assertEqual(breakdown["skills_coverage"]["weight"], 25)
        self.assertEqual(breakdown["formatting"]["weight"], 15)
        self.assertEqual(breakdown["quantified_impact"]["weight"], 20)

    def test_score_bounds(self):
        """Ensure score is always strictly between 0.0 and 100.0."""
        result = calculate_ats_score(self.sample_resume_high_match, self.sample_jd)
        self.assertGreaterEqual(result["total_score"], 0.0)
        self.assertLessEqual(result["total_score"], 100.0)

    def test_empty_inputs(self):
        """Empty inputs should yield 0.0 score safely without crashing."""
        result = calculate_ats_score("", "")
        self.assertEqual(result["total_score"], 0.0)
        self.assertEqual(result["breakdown"]["keyword_match"]["score"], 0.0)
        self.assertEqual(result["breakdown"]["formatting"]["score"], 0.0)

        # Non-empty resume against empty JD
        result2 = calculate_ats_score(self.sample_resume_high_match, "")
        self.assertGreaterEqual(result2["total_score"], 0.0)
        self.assertLessEqual(result2["total_score"], 100.0)

    def test_high_match_candidate(self):
        """A well-formatted, keyword-rich resume should achieve a high ATS score (> 75)."""
        parsed_resume = {
            "name": "Alex Johnson",
            "email": "alex.johnson@email.com",
            "skills": ["python", "pytorch", "docker", "kubernetes", "aws", "fastapi", "ci/cd", "machine learning"],
            "experience": ["Senior AI Engineer"],
            "education": ["B.S. in Computer Science"],
            "projects": ["Open Source LLM Gateway"]
        }
        result = calculate_ats_score(
            self.sample_resume_high_match,
            self.sample_jd,
            parsed_resume=parsed_resume
        )

        self.assertGreater(result["total_score"], 75.0)
        self.assertGreater(result["breakdown"]["keyword_match"]["score"], 60.0)
        self.assertGreater(result["breakdown"]["skills_coverage"]["score"], 70.0)
        self.assertEqual(result["breakdown"]["formatting"]["score"], 100.0)
        self.assertGreater(result["breakdown"]["quantified_impact"]["score"], 70.0)

        # Check matched keywords
        self.assertTrue(len(result["matched_keywords"]) > 0)
        self.assertIn("python", [k.lower() for k in result["matched_skills"]])

    def test_low_match_candidate(self):
        """A candidate in an unrelated field should receive a low keyword & skills score (< 40)."""
        result = calculate_ats_score(self.sample_resume_low_match, self.sample_jd)
        self.assertLess(result["breakdown"]["keyword_match"]["score"], 25.0)
        self.assertLess(result["breakdown"]["skills_coverage"]["score"], 20.0)

    def test_extract_skills_from_text(self):
        """Test exact boundary skill extraction."""
        text = "Experienced in Python, Docker, and AWS. Also knows React and PostgreSQL."
        skills = extract_skills_from_text(text)
        self.assertIn("python", skills)
        self.assertIn("docker", skills)
        self.assertIn("aws", skills)
        self.assertIn("react", skills)
        self.assertIn("postgresql", skills)
        self.assertNotIn("java", skills)  # Ensure false positive avoidance

    def test_formatting_completeness(self):
        """Test detection of standard resume sections."""
        complete_text = """
        Jane Doe
        jane@example.com
        WORK EXPERIENCE: Software Engineer at Acme Corp.
        EDUCATION: University of Michigan B.S.
        SKILLS: Python, SQL.
        PROJECTS: Website redesign.
        """
        score, found, missing = calculate_formatting_score(complete_text)
        self.assertEqual(score, 100.0)
        self.assertEqual(len(missing), 0)

        # Missing email and projects
        partial_text = """
        WORK EXPERIENCE: Cashier at Store.
        EDUCATION: High School.
        SKILLS: Customer service.
        """
        score_part, found_part, missing_part = calculate_formatting_score(partial_text)
        self.assertLess(score_part, 100.0)
        self.assertTrue(any("Email" in m for m in missing_part))

    def test_quantified_impact_detection(self):
        """Test extraction of metrics and strong action verbs."""
        strong_bullets = """
        - Spearheaded engineering initiative, increasing revenue by 35% ($500K).
        - Architected cloud platform serving 1,000,000 users with 99.9% reliability.
        - Automated CI/CD test suite, reducing release time from 4 hours to 15 minutes.
        - Optimized database queries resulting in a 10x throughput boost.
        """
        score, quant_count, verbs = calculate_impact_score(strong_bullets)
        self.assertGreaterEqual(quant_count, 4)
        self.assertIn("Spearheaded", verbs)
        self.assertIn("Architected", verbs)
        self.assertIn("Automated", verbs)
        self.assertIn("Optimized", verbs)
        self.assertGreater(score, 70.0)


if __name__ == "__main__":
    unittest.main()
