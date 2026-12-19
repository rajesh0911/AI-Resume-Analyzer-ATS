"""
scorer.py - ATS Scoring & Keyword Analysis Engine

Calculates an overall ATS score (0-100) based on 4 weighted pillars:
1. Keyword match with Job Description (TF-IDF Cosine Similarity + Exact Matching): 40%
2. Skills coverage: 25%
3. Formatting and section completeness: 15%
4. Project quality and quantified impact: 20%

Also identifies matched and missing keywords between the resume and job description.
"""

import re
from typing import Dict, List, Set, Tuple, Any
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Curated dictionary of common tech, business, and industry skills/tools
KNOWN_SKILLS = {
    # Programming Languages
    "python", "javascript", "typescript", "java", "c++", "c#", "go", "golang", "rust",
    "ruby", "php", "swift", "kotlin", "scala", "r", "matlab", "dart", "html", "css",
    "sql", "nosql", "bash", "shell", "powershell",

    # Frameworks & Libraries
    "react", "angular", "vue", "next.js", "node.js", "express", "django", "flask",
    "fastapi", "spring boot", "asp.net", "rails", "laravel", "pytorch", "tensorflow",
    "keras", "scikit-learn", "pandas", "numpy", "opencv", "tailwind", "bootstrap",
    "graphql", "rest api", "grpc", "redux", "jquery",

    # Cloud, DevOps & Tools
    "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "terraform",
    "ansible", "jenkins", "gitlab ci", "github actions", "ci/cd", "linux", "git",
    "jira", "confluence", "nginx", "apache", "kafka", "rabbitmq", "redis",
    "elasticsearch", "postgresql", "mysql", "mongodb", "dynamodb", "snowflake",
    "bigquery", "airflow", "spark", "hadoop",

    # Methodologies & Disciplines
    "agile", "scrum", "kanban", "devops", "mlops", "microservices", "system design",
    "object-oriented programming", "tdd", "unit testing", "data structures",
    "algorithms", "cybersecurity", "machine learning", "deep learning", "nlp",
    "computer vision", "generative ai", "llm", "data engineering", "business intelligence",
    "data analysis", "seo", "product management", "ui/ux", "wireframing"
}

# Strong executive and technical action verbs favored by ATS scanners & hiring managers
ACTION_VERBS = {
    "accelerated", "achieved", "acquired", "administered", "advised", "allocated",
    "analyzed", "appraised", "architected", "assembled", "audited", "automated",
    "boosted", "budgeted", "built", "centralized", "championed", "coached",
    "collaborated", "compiled", "composed", "computed", "conceived", "conducted",
    "configured", "consolidated", "constructed", "consulted", "controlled",
    "converted", "coordinated", "created", "cultivated", "customized", "debugged",
    "decreased", "defined", "delegated", "delivered", "deployed", "designed",
    "developed", "devised", "diagnosed", "directed", "discovered", "documented",
    "doubled", "drafted", "drove", "earned", "eliminated", "enabled", "enacted",
    "engineered", "enhanced", "established", "estimated", "evaluated", "executed",
    "expanded", "expedited", "fabricated", "facilitated", "forecasted", "formulated",
    "fostered", "founded", "generated", "guided", "handled", "headed", "identified",
    "implemented", "improved", "increased", "initiated", "innovated", "inspected",
    "installed", "instituted", "instructed", "integrated", "intensified", "interpreted",
    "introduced", "invented", "investigated", "launched", "lead", "led", "leveraged",
    "maintained", "managed", "maximized", "mentored", "migrated", "minimized",
    "modernized", "monitored", "motivated", "negotiated", "operated", "optimized",
    "orchestrated", "organized", "originated", "overhauled", "oversaw", "partnered",
    "performed", "pioneered", "planned", "prepared", "presented", "produced",
    "programmed", "promoted", "proposed", "published", "rebuilt", "reconciled",
    "redesigned", "reduced", "refactored", "refined", "reformed", "remodeled",
    "reorganized", "repaired", "replaced", "resolved", "restructured", "revamped",
    "reviewed", "revitalized", "saved", "scaled", "scheduled", "screened",
    "secured", "selected", "shaped", "simplified", "solved", "spearheaded",
    "standardized", "steered", "streamlined", "strengthened", "structured",
    "supervised", "surpassed", "synthesized", "systematized", "targeted",
    "tested", "trained", "transferred", "transformed", "translated", "troubleshot",
    "unified", "upgraded", "utilized", "validated", "verified", "visualized"
}

# Regex pattern for finding quantified business & technical metrics
QUANT_PATTERNS = [
    r"\b\d+(?:\.\d+)?%\b",                                        # Percentages: 45%, 99.9%
    r"\$\s*\d+(?:,\d{3})*(?:\.\d+)?[kKmMbB]?(?:\s*(?:million|billion|thousand|usd))?\b",  # Money: $500K, $2M, $10,000
    r"\b\d+x\b",                                                  # Multipliers: 10x, 3x
    r"\b\d+(?:,\d{3})*\+?\s*(?:users|clients|customers|subscribers|downloads|requests|queries|tps|qps|rps|stars|forks|commits|prs|endpoints|records|servers|nodes|pipelines|models|visitors|views|pageviews)\b",
    r"\b(?:reduced|increased|improved|saved|boosted|grew|cut|decreased)\b[^\n,.;]*?\b\d+", # Action + number
    r"\b\d+\s*(?:ms|seconds|minutes|hours|days|weeks|months|years)\b",                      # Latency/time savings: 200ms, 3 days
    r"\b\d{2,}\b"                                                 # Any multi-digit count: 50, 100, 500
]


def extract_skills_from_text(text: str) -> Set[str]:
    """
    Extracts matching skills from arbitrary text using curated skill terminology.
    Handles exact word-boundary matching.
    """
    if not text:
        return set()

    found_skills = set()
    text_lower = f" {text.lower()} "

    for skill in KNOWN_SKILLS:
        # Check boundary with regex to prevent substring false-positives
        # e.g. "c" shouldn't match in "cat", "go" shouldn't match in "good"
        escaped_skill = re.escape(skill)
        pattern = rf"(?:\b|(?<=\W)){escaped_skill}(?:\b|(?=\W))"
        if re.search(pattern, text_lower):
            found_skills.add(skill)

    return found_skills


# Common generic stop words that often slip through standard stop words in job descriptions
JD_NOISE_WORDS = {
    "seeking", "experienced", "experience", "required", "requirements", "skills",
    "skilled", "strong", "background", "ideal", "candidate", "role", "position",
    "responsibilities", "responsible", "working", "work", "proven", "track", "record",
    "ability", "must", "plus", "years", "year", "team", "environment", "excellent",
    "join", "looking", "apply", "opportunity", "hands"
}


def extract_top_jd_keywords(jd_text: str, top_n: int = 25) -> List[str]:
    """
    Extracts the most salient keywords and key phrases from the Job Description
    using domain skills combined with high-value TF-IDF terminology.
    Filters out generic job posting boilerplate words.
    """
    if not jd_text or not jd_text.strip():
        return []

    # 1. First extract known domain skills mentioned in the JD
    jd_skills = extract_skills_from_text(jd_text)

    # 2. Extract technical unigrams and meaningful bigrams using TF-IDF
    ranked_terms = []
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=60,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_\-\.\+]{1,}\b"
        )
        tfidf_matrix = vectorizer.fit_transform([jd_text])
        feature_names = vectorizer.get_feature_names_out()
        scores = tfidf_matrix.toarray()[0]

        for i in np.argsort(scores)[::-1]:
            term = feature_names[i].lower()
            # Skip noise words and multi-word terms composed purely of noise words
            term_parts = term.split()
            if any(p in JD_NOISE_WORDS for p in term_parts):
                continue
            if len(term) > 2 and term not in jd_skills:
                ranked_terms.append(term)
    except Exception:
        ranked_terms = []

    # Combine domain skills first, then distinctive domain terms
    combined = list(sorted(jd_skills))
    for term in ranked_terms:
        if term not in combined and len(combined) < top_n:
            combined.append(term)

    return combined[:top_n]


def calculate_keyword_match(
    resume_text: str,
    job_description: str
) -> Tuple[float, List[str], List[str]]:
    """
    Computes keyword match score (0-100) using:
    - TF-IDF Cosine Similarity between resume text and JD text (50% of this subscore)
    - Exact JD keyword & skill overlap (50% of this subscore)

    Returns:
        (score, matched_keywords, missing_keywords)
    """
    if not resume_text.strip() or not job_description.strip():
        return 0.0, [], []

    # 1. TF-IDF Cosine Similarity
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        tfidf_matrix = vectorizer.fit_transform([job_description, resume_text])
        cos_sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
        # In resume-JD matching, TF-IDF cosine similarity of 0.35+ represents
        # an exceptionally high vocabulary overlap. We calibrate so 0.35 -> 85+.
        tfidf_scaled = min(100.0, (cos_sim / 0.38) * 100.0)
    except Exception:
        tfidf_scaled = 0.0

    # 2. Extract JD keywords and test presence in resume
    jd_keywords = extract_top_jd_keywords(job_description, top_n=20)
    matched_keywords = []
    missing_keywords = []

    resume_text_lower = f" {resume_text.lower()} "

    for kw in jd_keywords:
        pattern = rf"(?:\b|(?<=\W)){re.escape(kw.lower())}(?:\b|(?=\W))"
        if re.search(pattern, resume_text_lower):
            matched_keywords.append(kw)
        else:
            missing_keywords.append(kw)

    total_kws = len(jd_keywords)
    overlap_score = (len(matched_keywords) / total_kws * 100.0) if total_kws > 0 else 0.0

    # Combined keyword subscore: 45% TF-IDF cosine similarity + 55% keyword presence
    blended_score = round(0.45 * tfidf_scaled + 0.55 * overlap_score, 1)
    blended_score = max(0.0, min(100.0, blended_score))

    return float(blended_score), matched_keywords, missing_keywords


def calculate_skills_coverage(
    resume_skills: List[str],
    resume_text: str,
    job_description: str
) -> Tuple[float, List[str], List[str]]:
    """
    Computes skills coverage score (0-100).
    Checks how many required/desired skills from the JD are demonstrated by the candidate.

    Returns:
        (score, matched_skills, missing_skills)
    """
    if not resume_text.strip() or not job_description.strip():
        return 0.0, [], []

    # Skills extracted from the JD
    jd_skills = extract_skills_from_text(job_description)

    # Candidate skills from parsed list + resume text regex
    candidate_skills = set(s.strip().lower() for s in (resume_skills or []))
    candidate_skills.update(extract_skills_from_text(resume_text))

    if not jd_skills:
        # If JD specifies no recognizable tech skills, evaluate based on general skills found
        if candidate_skills:
            return 80.0, sorted(list(candidate_skills))[:10], []
        return 50.0, [], []

    matched = sorted(list(jd_skills.intersection(candidate_skills)))
    missing = sorted(list(jd_skills.difference(candidate_skills)))

    coverage_ratio = len(matched) / len(jd_skills)
    score = round(min(100.0, coverage_ratio * 100.0), 1)

    return float(score), matched, missing


def calculate_formatting_score(
    resume_text: str,
    parsed_resume: Dict[str, Any] = None
) -> Tuple[float, List[str], List[str]]:
    """
    Evaluates formatting and structural completeness of the resume (0-100).
    Inspects standard sections (Contact, Experience, Skills, Education, Projects)
    and resume length sanity.

    Returns:
        (score, sections_found, sections_missing)
    """
    if not resume_text.strip():
        return 0.0, [], ["All Sections Missing"]

    text_lower = resume_text.lower()
    sections_found = []
    sections_missing = []

    # Section rules and their relative weights in formatting (total 100)
    # 1. Contact information (20 pts)
    has_email = bool(re.search(r"[\w\.-]+@[\w\.-]+\.\w+", resume_text))
    if has_email:
        sections_found.append("Contact Information (Email / Phone)")
    else:
        sections_missing.append("Contact Information (Valid Email Missing)")

    # 2. Work Experience (25 pts)
    exp_pattern = r"\b(experience|work history|employment|career history|professional background|work experience)\b"
    has_exp = bool(re.search(exp_pattern, text_lower)) or bool(parsed_resume and parsed_resume.get("experience"))
    if has_exp:
        sections_found.append("Work Experience")
    else:
        sections_missing.append("Work Experience Section")

    # 3. Skills Section (20 pts)
    skills_pattern = r"\b(skills|technical skills|technologies|proficiencies|competencies|tech stack)\b"
    has_skills = bool(re.search(skills_pattern, text_lower)) or bool(parsed_resume and parsed_resume.get("skills"))
    if has_skills:
        sections_found.append("Skills & Technologies")
    else:
        sections_missing.append("Skills Section")

    # 4. Education (20 pts)
    edu_pattern = r"\b(education|academic|university|college|degree|bachelor|master|phd|b\.s|b\.tech|m\.s)\b"
    has_edu = bool(re.search(edu_pattern, text_lower)) or bool(parsed_resume and parsed_resume.get("education"))
    if has_edu:
        sections_found.append("Education Section")
    else:
        sections_missing.append("Education Section")

    # 5. Projects or Portfolio (15 pts)
    proj_pattern = r"\b(projects|portfolio|personal projects|key projects|open source)\b"
    has_proj = bool(re.search(proj_pattern, text_lower)) or bool(parsed_resume and parsed_resume.get("projects"))
    if has_proj:
        sections_found.append("Projects / Portfolio")
    else:
        sections_missing.append("Projects / Portfolio Section")

    # Base score from section presence
    score = 0.0
    if has_email:
        score += 20.0
    if has_exp:
        score += 25.0
    if has_skills:
        score += 20.0
    if has_edu:
        score += 20.0
    if has_proj:
        score += 15.0

    # Sanity check: Only penalize if resume is an extreme placeholder/stub (< 15 words)
    word_count = len(resume_text.split())
    if word_count < 15:
        score = max(10.0, score * 0.4)

    return float(round(min(100.0, score), 1)), sections_found, sections_missing


def calculate_impact_score(resume_text: str) -> Tuple[float, int, List[str]]:
    """
    Evaluates project quality and quantified impact (0-100).
    Checks for:
    1. Quantified business/engineering metrics (percentages, dollar amounts, multipliers, counts).
    2. Strong action verbs (built, spearheaded, optimized, accelerated, etc.).

    Returns:
        (score, quant_metrics_count, action_verbs_found)
    """
    if not resume_text.strip():
        return 0.0, 0, []

    text_lower = resume_text.lower()

    # 1. Count occurrences of quantified metrics
    total_quant_matches = 0
    for pat in QUANT_PATTERNS:
        matches = re.findall(pat, text_lower)
        total_quant_matches += len(matches)

    # 2. Count distinct strong action verbs
    found_verbs = set()
    for verb in ACTION_VERBS:
        # Match verb as distinct word
        pattern = rf"\b{re.escape(verb)}\b"
        if re.search(pattern, text_lower):
            found_verbs.add(verb.capitalize())

    # Scoring metric:
    # - Metric points: Up to 50 pts (target >= 5 quantified accomplishments)
    quant_score = min(50.0, (total_quant_matches / 5.0) * 50.0)

    # - Action verb points: Up to 50 pts (target >= 8 distinct strong action verbs)
    verb_score = min(50.0, (len(found_verbs) / 8.0) * 50.0)

    total_score = round(quant_score + verb_score, 1)
    return total_score, total_quant_matches, sorted(list(found_verbs))


def calculate_ats_score(
    resume_text: str,
    job_description: str,
    parsed_resume: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Calculates the complete ATS Score (0 - 100) and breakdown based on 4 pillars:
    - Keyword Match (40%)
    - Skills Coverage (25%)
    - Formatting & Completeness (15%)
    - Project Quality & Quantified Impact (20%)

    Returns a comprehensive dictionary with total score, sub-scores, weights,
    matched/missing keywords, matched/missing skills, and structural analysis.
    """
    # Defensive default if parsed_resume is None
    if parsed_resume is None:
        parsed_resume = {}

    if not resume_text or not resume_text.strip():
        return {
            "total_score": 0.0,
            "breakdown": {
                "keyword_match": {
                    "score": 0.0, "weight": 40, "weighted_score": 0.0,
                    "description": "TF-IDF similarity & exact JD keyword matching"
                },
                "skills_coverage": {
                    "score": 0.0, "weight": 25, "weighted_score": 0.0,
                    "description": "Coverage of required technical & domain skills"
                },
                "formatting": {
                    "score": 0.0, "weight": 15, "weighted_score": 0.0,
                    "description": "Presence of essential sections & standard layout"
                },
                "quantified_impact": {
                    "score": 0.0, "weight": 20, "weighted_score": 0.0,
                    "description": "Strong action verbs & measurable data metrics"
                }
            },
            "matched_keywords": [],
            "missing_keywords": [],
            "matched_skills": [],
            "missing_skills": [],
            "quant_metrics_count": 0,
            "action_verbs": [],
            "sections_found": [],
            "sections_missing": ["All Sections Missing"]
        }

    skills_list = parsed_resume.get("skills", [])

    # Pillar 1: Keyword Match (40%)
    kw_score, matched_kws, missing_kws = calculate_keyword_match(
        resume_text, job_description
    )

    # Pillar 2: Skills Coverage (25%)
    skills_score, matched_skills, missing_skills = calculate_skills_coverage(
        skills_list, resume_text, job_description
    )

    # Pillar 3: Formatting & Completeness (15%)
    format_score, sections_found, sections_missing = calculate_formatting_score(
        resume_text, parsed_resume
    )

    # Pillar 4: Project Quality & Quantified Impact (20%)
    impact_score, quant_count, action_verbs = calculate_impact_score(resume_text)

    # Weights
    W_KEYWORD = 0.40
    W_SKILLS = 0.25
    W_FORMAT = 0.15
    W_IMPACT = 0.20

    # Overall Weighted Score
    total_score = round(
        (kw_score * W_KEYWORD) +
        (skills_score * W_SKILLS) +
        (format_score * W_FORMAT) +
        (impact_score * W_IMPACT),
        1
    )
    # Guarantee bounds [0.0, 100.0]
    total_score = float(max(0.0, min(100.0, total_score)))

    return {
        "total_score": total_score,
        "breakdown": {
            "keyword_match": {
                "score": kw_score,
                "weight": 40,
                "weighted_score": round(kw_score * W_KEYWORD, 1),
                "description": "TF-IDF similarity & exact JD keyword matching"
            },
            "skills_coverage": {
                "score": skills_score,
                "weight": 25,
                "weighted_score": round(skills_score * W_SKILLS, 1),
                "description": "Coverage of required technical & domain skills"
            },
            "formatting": {
                "score": format_score,
                "weight": 15,
                "weighted_score": round(format_score * W_FORMAT, 1),
                "description": "Presence of essential sections & standard layout"
            },
            "quantified_impact": {
                "score": impact_score,
                "weight": 20,
                "weighted_score": round(impact_score * W_IMPACT, 1),
                "description": "Strong action verbs & measurable data metrics"
            }
        },
        "matched_keywords": matched_kws,
        "missing_keywords": missing_kws,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "quant_metrics_count": quant_count,
        "action_verbs": action_verbs,
        "sections_found": sections_found,
        "sections_missing": sections_missing
    }
