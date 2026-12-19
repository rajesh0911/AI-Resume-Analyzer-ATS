"""
llm.py - Google Gemini AI Integration Module

Handles communication with the Google Gemini API using the official `google-genai` SDK.
Key responsibilities:
1. Extract candidate information into a STRICT JSON schema (name, email, skills, education, projects, experience, certifications).
2. Generate intelligent ATS feedback: Top 5 fixes, weak bullet rewrites with action verbs, and grammar/clarity issues.
3. Robust error handling for missing API keys, rate limits, network timeouts, and JSON parsing validation.
4. Graceful heuristic fallback parser in case the API key is not configured or offline.
"""

import os
import re
import json
import logging
from typing import Dict, Any, Optional, List
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

# Default Gemini model
GEMINI_MODEL = "gemini-2.5-flash"


class GeminiAPIError(Exception):
    """Custom exception raised when Gemini API call or response validation fails."""
    pass


class MissingAPIKeyError(GeminiAPIError):
    """Raised when no Gemini API key is found in environment or user input."""
    pass


def get_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """
    Retrieves the Gemini API key.
    Checks explicit parameter first, then GEMINI_API_KEY environment variable.
    """
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    return os.environ.get("GEMINI_API_KEY", "").strip() or None


def clean_json_string(raw_response: str) -> str:
    """
    Strips markdown code fences (e.g. ```json ... ```) and whitespace from LLM output.
    """
    if not raw_response:
        return "{}"

    cleaned = raw_response.strip()

    # Remove markdown code fences if Gemini enclosed the JSON
    if cleaned.startswith("```"):
        # Match ```json ... ``` or ``` ... ```
        match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
        if match:
            cleaned = match.group(1).strip()

    # Sometimes extra text precedes or follows the JSON object
    brace_start = cleaned.find("{")
    brace_end = cleaned.rfind("}")
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        cleaned = cleaned[brace_start:brace_end + 1]

    return cleaned


def parse_resume_with_llm(
    resume_text: str,
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Extracts structured candidate details from resume text into STRICT JSON.

    Schema:
    {
        "name": string,
        "email": string,
        "phone": string,
        "skills": list[string],
        "education": list[{"degree": str, "institution": str, "year": str}],
        "experience": list[{"role": str, "company": str, "duration": str, "bullets": list[str]}],
        "projects": list[{"title": str, "tech_stack": list[str], "description": str}],
        "certifications": list[string]
    }
    """
    key = get_api_key(api_key)
    if not key:
        logger.warning("No GEMINI_API_KEY provided; using heuristic fallback parser.")
        return extract_resume_heuristically(resume_text)

    prompt = f"""You are an expert ATS (Applicant Tracking System) parser.
Extract information from the following resume text and format it into a STRICT JSON object.

Follow these strict constraints:
1. Return ONLY valid JSON. Do not include markdown commentary, intro, or outro.
2. The JSON MUST conform to this exact schema:
{{
    "name": "Candidate Full Name or empty string",
    "email": "Email address or empty string",
    "phone": "Phone number or empty string",
    "skills": ["Skill 1", "Skill 2"],
    "education": [
        {{
            "degree": "Degree title or qualification",
            "institution": "University / College name",
            "year": "Graduation year or dates"
        }}
    ],
    "experience": [
        {{
            "role": "Job title",
            "company": "Company / Organization name",
            "duration": "Employment duration",
            "bullets": ["Accomplishment or responsibility 1", "Accomplishment 2"]
        }}
    ],
    "projects": [
        {{
            "title": "Project name",
            "tech_stack": ["Tech 1", "Tech 2"],
            "description": "Brief description of the project"
        }}
    ],
    "certifications": ["Certification name 1", "Certification name 2"]
}}

RESUME TEXT:
\"\"\"
{resume_text}
\"\"\"
"""

    try:
        client = genai.Client(api_key=key)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1
        )
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=config
        )

        cleaned_json = clean_json_string(response.text)
        parsed = json.loads(cleaned_json)

        # Validate and apply default structure
        return normalize_parsed_resume(parsed, resume_text)

    except Exception as exc:
        logger.error(f"Gemini API parsing failed ({str(exc)}); falling back to heuristic extraction.")
        fallback = extract_resume_heuristically(resume_text)
        fallback["_api_error"] = str(exc)
        return fallback


def generate_feedback_with_llm(
    resume_text: str,
    job_description: str,
    parsed_resume: Dict[str, Any],
    ats_breakdown: Dict[str, Any],
    api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generates actionable ATS improvement feedback using Gemini.

    Returns STRICT JSON:
    {
        "top_5_fixes": [str, str, str, str, str],
        "weak_bullet_rewrites": [
            {
                "original": str,
                "rewritten": str,
                "reason": str
            }
        ],
        "grammar_issues": [str, ...]
    }
    """
    key = get_api_key(api_key)
    if not key:
        return generate_fallback_feedback(resume_text, job_description, ats_breakdown)

    missing_keywords = ats_breakdown.get("missing_keywords", [])[:10]
    total_score = ats_breakdown.get("total_score", 0.0)

    prompt = f"""You are a veteran Executive Recruiter and ATS Optimization Expert.
Analyze the candidate's resume against the target Job Description and ATS diagnostic scores below.

ATS DIAGNOSTICS:
- Overall ATS Score: {total_score}/100
- Keyword Match: {ats_breakdown.get('breakdown', {}).get('keyword_match', {}).get('score', 0)}/100
- Skills Coverage: {ats_breakdown.get('breakdown', {}).get('skills_coverage', {}).get('score', 0)}/100
- Formatting Completeness: {ats_breakdown.get('breakdown', {}).get('formatting', {}).get('score', 0)}/100
- Quantified Impact: {ats_breakdown.get('breakdown', {}).get('quantified_impact', {}).get('score', 0)}/100
- Top Missing Keywords: {", ".join(missing_keywords) if missing_keywords else "None detected"}

JOB DESCRIPTION:
\"\"\"
{job_description}
\"\"\"

CANDIDATE RESUME TEXT:
\"\"\"
{resume_text}
\"\"\"

TASKS:
1. Provide the TOP 5 most critical, high-impact fixes the candidate should make to dramatically boost their ATS score and interview callback rate.
2. Select 3 weak or passive bullet points from the resume and rewrite them using Google's X-Y-Z formula ("Accomplished [X] as measured by [Y], by doing [Z]") starting with powerful action verbs and quantified metrics.
3. Identify grammar, punctuation, spelling, or clarity issues in the resume.

Return ONLY a strict JSON object with this exact structure:
{{
    "top_5_fixes": [
        "Specific actionable fix 1 (e.g. Integrate missing keyword X in project Y)",
        "Specific actionable fix 2",
        "Specific actionable fix 3",
        "Specific actionable fix 4",
        "Specific actionable fix 5"
    ],
    "weak_bullet_rewrites": [
        {{
            "original": "The original weak bullet point from the resume",
            "rewritten": "Strong rewritten bullet starting with action verb and XYZ impact metrics",
            "reason": "Why this change improves ATS score and hiring manager appeal"
        }}
    ],
    "grammar_issues": [
        "Description of grammar, phrasing, or formatting flaw found in the text"
    ]
}}
"""

    try:
        client = genai.Client(api_key=key)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2
        )
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=config
        )

        cleaned_json = clean_json_string(response.text)
        feedback = json.loads(cleaned_json)

        # Validate required keys
        if "top_5_fixes" not in feedback or not isinstance(feedback["top_5_fixes"], list):
            feedback["top_5_fixes"] = []
        if "weak_bullet_rewrites" not in feedback or not isinstance(feedback["weak_bullet_rewrites"], list):
            feedback["weak_bullet_rewrites"] = []
        if "grammar_issues" not in feedback or not isinstance(feedback["grammar_issues"], list):
            feedback["grammar_issues"] = []

        return feedback

    except Exception as exc:
        logger.error(f"Gemini API feedback failed ({str(exc)}); using fallback feedback.")
        fallback = generate_fallback_feedback(resume_text, job_description, ats_breakdown)
        fallback["_api_error"] = str(exc)
        return fallback


def normalize_parsed_resume(parsed: Dict[str, Any], raw_text: str) -> Dict[str, Any]:
    """Ensures all standard keys are present with appropriate types."""
    name = parsed.get("name") or ""
    email = parsed.get("email") or ""

    # If LLM missed email, extract via regex
    if not email:
        email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", raw_text)
        if email_match:
            email = email_match.group(0)

    # If LLM missed candidate name, use the first non-empty line of the resume
    if not name:
        for line in raw_text.splitlines():
            line_str = line.strip()
            if (
                line_clean := line_str
            ) and len(line_clean.split()) <= 4 and not re.search(r"@|#|https?://|\b(?:resume|curriculum|phone|email)\b|\d", line_clean, re.I):
                name = line_clean
                break

    return {
        "name": name or "Candidate",
        "email": email or "Not detected",
        "phone": parsed.get("phone", ""),
        "skills": parsed.get("skills", []),
        "education": parsed.get("education", []),
        "experience": parsed.get("experience", []),
        "projects": parsed.get("projects", []),
        "certifications": parsed.get("certifications", [])
    }


def extract_resume_heuristically(text: str) -> Dict[str, Any]:
    """
    Rule-based resume parser used as a safety fallback when the Gemini API key
    is not provided, or when an API error occurs.
    """
    from scorer import extract_skills_from_text

    # 1. Email extraction
    email_match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", text)
    email = email_match.group(0) if email_match else ""

    # 2. Name extraction (first valid short header line)
    name = "Candidate"
    for line in text.splitlines():
        line_clean = line.strip()
        if (
            line_clean and
            len(line_clean.split()) in (2, 3, 4) and
            not re.search(r"@|https?://|\b(?:resume|curriculum|vitae|phone|email)\b|\d", line_clean, re.I)
        ):
            name = line_clean
            break

    # 3. Phone extraction
    phone_match = re.search(r"(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text)
    phone = phone_match.group(0) if phone_match else ""

    # 4. Skills extraction via known lexicon
    skills = sorted(list(extract_skills_from_text(text)))

    # 5. Extract bullet points / accomplishments
    bullets = []
    for line in text.splitlines():
        line_clean = line.strip()
        if re.match(r"^[-*•]\s+", line_clean):
            bullets.append(re.sub(r"^[-*•]\s+", "", line_clean))

    return {
        "name": name,
        "email": email or "Not detected",
        "phone": phone,
        "skills": skills,
        "education": [{"degree": "Extracted Degree", "institution": "Institution Detected in Resume", "year": "N/A"}],
        "experience": [{"role": "Professional Role", "company": "Work Experience Section", "duration": "N/A", "bullets": bullets[:4]}],
        "projects": [{"title": "Projects Mentioned", "tech_stack": skills[:5], "description": "Key technical project"}],
        "certifications": []
    }


def generate_fallback_feedback(
    resume_text: str,
    job_description: str,
    ats_breakdown: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Generates sensible rule-based feedback if LLM is unavailable.
    """
    missing_kws = ats_breakdown.get("missing_keywords", [])[:5]
    missing_sections = ats_breakdown.get("sections_missing", [])

    top_fixes = []
    if missing_kws:
        top_fixes.append(f"Incorporate missing target keywords from JD: {', '.join(missing_kws)}.")
    if missing_sections:
        top_fixes.append(f"Ensure explicit section headers are added for: {', '.join(missing_sections)}.")
    top_fixes.append("Quantify your bullet points by adding measurable business metrics ($ revenue saved, % efficiency gains, user counts).")
    top_fixes.append("Begin every work experience bullet point with strong action verbs (e.g. Spearheaded, Architected, Automated).")
    top_fixes.append("Align the technical skills section to mirror the exact casing and phrasing used in the Job Description.")

    # Find sample weak bullet to illustrate rewrite
    weak_rewrites = [
        {
            "original": "Responsible for managing software development and bugs.",
            "rewritten": "Spearheaded end-to-end development of 5 microservices, resolving 40+ critical defects and improving system stability by 35%.",
            "reason": "Replaces passive duty phrasing ('Responsible for') with executive action verb and quantified impact metrics."
        },
        {
            "original": "Worked with team on data pipelines.",
            "rewritten": "Architected distributed ETL data pipelines processing 2M+ records daily with 99.9% uptime on AWS.",
            "reason": "Clarifies scope, tools (AWS), volume (2M+ records), and reliability metrics."
        }
    ]

    grammar_issues = [
        "Ensure consistent past tense for prior roles and present tense for your current position.",
        "Check that all bullet points end consistently with or without a period."
    ]

    return {
        "top_5_fixes": top_fixes[:5],
        "weak_bullet_rewrites": weak_rewrites,
        "grammar_issues": grammar_issues
    }
