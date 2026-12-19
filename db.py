"""
db.py - SQLite Database Storage Module

Stores resume analysis records in a local SQLite database (`resume_ats.db`).
Provides CRUD operations for storing analyses, loading history, and retrieving reports.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Dict, Any, List, Optional

# Default database file in the project folder
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resume_ats.db")


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Creates a connection with row-factory enabled for dictionary-like access."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    """Initializes the SQLite schema if the table does not exist."""
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                candidate_name TEXT,
                email TEXT,
                file_name TEXT,
                job_title TEXT,
                job_description TEXT,
                ats_score REAL NOT NULL,
                keyword_score REAL NOT NULL,
                skills_score REAL NOT NULL,
                format_score REAL NOT NULL,
                impact_score REAL NOT NULL,
                matched_keywords TEXT,
                missing_keywords TEXT,
                parsed_resume TEXT,
                llm_feedback TEXT
            )
        """)
        conn.commit()


def save_analysis(
    candidate_name: str,
    email: str,
    file_name: str,
    job_title: str,
    job_description: str,
    ats_breakdown: Dict[str, Any],
    parsed_resume: Dict[str, Any],
    llm_feedback: Dict[str, Any],
    db_path: str = DB_PATH
) -> int:
    """
    Saves a completed resume analysis into the SQLite database.

    Returns:
        int: The primary key ID of the newly inserted record.
    """
    init_db(db_path)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_score = ats_breakdown.get("total_score", 0.0)
    sub = ats_breakdown.get("breakdown", {})

    keyword_score = sub.get("keyword_match", {}).get("score", 0.0)
    skills_score = sub.get("skills_coverage", {}).get("score", 0.0)
    format_score = sub.get("formatting", {}).get("score", 0.0)
    impact_score = sub.get("quantified_impact", {}).get("score", 0.0)

    matched_kw_json = json.dumps(ats_breakdown.get("matched_keywords", []))
    missing_kw_json = json.dumps(ats_breakdown.get("missing_keywords", []))
    parsed_resume_json = json.dumps(parsed_resume)
    feedback_json = json.dumps(llm_feedback)

    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO analyses (
                timestamp, candidate_name, email, file_name, job_title, job_description,
                ats_score, keyword_score, skills_score, format_score, impact_score,
                matched_keywords, missing_keywords, parsed_resume, llm_feedback
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp, candidate_name, email, file_name, job_title, job_description,
            total_score, keyword_score, skills_score, format_score, impact_score,
            matched_kw_json, missing_kw_json, parsed_resume_json, feedback_json
        ))
        conn.commit()
        return cursor.lastrowid


def get_all_analyses(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Retrieves all historical analyses sorted by timestamp descending."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM analyses ORDER BY id DESC")
        rows = cursor.fetchall()

    results = []
    for r in rows:
        item = dict(r)
        # Parse JSON columns back into native Python types
        item["matched_keywords"] = json.loads(item["matched_keywords"] or "[]")
        item["missing_keywords"] = json.loads(item["missing_keywords"] or "[]")
        item["parsed_resume"] = json.loads(item["parsed_resume"] or "{}")
        item["llm_feedback"] = json.loads(item["llm_feedback"] or "{}")
        results.append(item)

    return results


def get_analysis_by_id(analysis_id: int, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetches a single analysis record by its primary key ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,))
        row = cursor.fetchone()

    if not row:
        return None

    item = dict(row)
    item["matched_keywords"] = json.loads(item["matched_keywords"] or "[]")
    item["missing_keywords"] = json.loads(item["missing_keywords"] or "[]")
    item["parsed_resume"] = json.loads(item["parsed_resume"] or "{}")
    item["llm_feedback"] = json.loads(item["llm_feedback"] or "{}")
    return item


def delete_analysis(analysis_id: int, db_path: str = DB_PATH) -> bool:
    """Deletes an analysis record by ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        conn.commit()
        return cursor.rowcount > 0


def clear_all_analyses(db_path: str = DB_PATH) -> None:
    """Removes all stored records from the database."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM analyses")
        conn.commit()
