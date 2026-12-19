# 📄 AI Resume Analyzer + ATS Web Application

An end-to-end, beginner-friendly, and production-ready **AI Resume Analyzer & ATS (Applicant Tracking System)** built with Python 3.11+, Streamlit, Google Gemini API (`google-genai` SDK), `pdfplumber`, `python-docx`, `scikit-learn`, and SQLite.

---

## 🌟 Key Features

1. **Multi-Format Resume Text Extraction**:
   - Supports both digital **PDF** (`pdfplumber`) and Word **DOCX** (`python-docx`).
   - Automatically detects and alerts users about **empty or scanned image-only PDFs**.

2. **Strict LLM Structured Extraction**:
   - Uses the official Google Gemini SDK (`google-genai`) with strict JSON schema constraints.
   - Extracts candidate name, email, phone, skills, education, experience, projects, and certifications.

3. **Multi-Pillar ATS Scoring Engine (0 - 100)**:
   - 🎯 **Keyword Match with Job Description (40%)**: Combines TF-IDF Cosine Similarity and exact keyword matching.
   - 🛠️ **Skills Coverage (25%)**: Evaluates overlap between candidate skills and JD requirements.
   - 📑 **Formatting & Section Completeness (15%)**: Assesses contact info, experience, education, skills, and projects.
   - 📈 **Project Quality & Quantified Impact (20%)**: Detects quantifiable business metrics (%, $, scale) and powerful executive action verbs.

4. **Visual Keyword & Skill Alignment**:
   - Green pills for matched keywords and skills.
   - Red/Amber pills for missing keywords to help candidates optimize their resumes before applying.

5. **AI Executive Feedback & Actionable Bullet Rewrites**:
   - **Top 5 High-Impact Fixes** tailored to the specific job description.
   - **Weak Bullet Point Rewrites**: Transforms passive duty descriptions into Google-style **X-Y-Z formula** bullets (*"Accomplished [X] as measured by [Y] by doing [Z]"*) starting with strong action verbs.
   - **Grammar & Clarity Detection**: Flags inconsistent tense, formatting, or phrasing flaws.

6. **Recruiter Mode (Bulk Candidate Ranking)**:
   - Upload multiple resumes at once to rank all candidates against a single Job Description.
   - Generates an interactive Candidate Leaderboard.
   - 1-click **Export to CSV**.

7. **SQLite Database & History Tracking**:
   - Every analysis is automatically saved locally to `resume_ats.db`.
   - Dedicated History page with search, filters, candidate drilldown inspection, and full CSV export.

---

## 📁 Project Structure

```text
resume-ats-analyzer/
├── app.py                 # Streamlit web application (UI, tabs, visual badges)
├── parser.py              # Document text extraction (PDF & DOCX, scanned PDF checks)
├── scorer.py              # ATS scoring engine (TF-IDF, skills coverage, impact, formatting)
├── llm.py                 # Gemini API integration (google-genai SDK, strict JSON, feedback)
├── db.py                  # SQLite database management (CRUD, history, search)
├── requirements.txt       # Project dependencies
├── README.md              # Documentation and guide
├── samples/               # Pre-packaged test resumes (PDF & DOCX)
└── tests/
    ├── test_scorer.py     # Unit tests for scoring logic, weights, and edge cases
    ├── test_parser.py     # Unit tests for PDF/DOCX text extraction
    └── test_db.py         # Unit tests for database operations
```

---

## 🚀 Quickstart Guide

### 1. Prerequisites
Ensure you have **Python 3.11+** installed on your system.

### 2. Set Up the Project Directory
Navigate to the project folder:
```bash
cd C:\Users\nivru\.gemini\antigravity\scratch\resume-ats-analyzer
```

### 3. Install Dependencies
```bash
python -m pip install -r requirements.txt
```

### 4. Configure Your Gemini API Key
Get a free API key from [Google AI Studio](https://aistudio.google.com/).

Set the key as an environment variable (recommended):
- **Windows (PowerShell)**:
  ```powershell
  $env:GEMINI_API_KEY="your-gemini-api-key-here"
  ```
- **Windows (CMD)**:
  ```cmd
  set GEMINI_API_KEY=your-gemini-api-key-here
  ```
- **macOS / Linux**:
  ```bash
  export GEMINI_API_KEY="your-gemini-api-key-here"
  ```

*(Alternatively, you can enter your key directly inside the app sidebar at runtime! If no key is set, the app runs in local heuristic fallback mode so you can test immediately.)*

### 5. Run the Streamlit Application
```bash
streamlit run app.py
```
Open your browser and navigate to: **`http://localhost:8501`**

---

## 🧪 Running Unit Tests

Run all unit tests using `pytest`:
```bash
python -m pytest tests
```
Or run using Python's standard `unittest`:
```bash
python -m unittest discover -s tests -p "test_*.py"
```

All 13 unit tests test:
- 4-pillar ATS weighting (40% + 25% + 15% + 20% = 100%)
- Bounds validation (0.0 to 100.0)
- Empty input & edge case handling
- Exact and TF-IDF keyword extraction
- Quantified metric patterns and action verbs
- Scanned PDF detection
- SQLite database persistence

---

## 📊 ATS Scoring Formula Breakdown

$$\text{ATS Score} = (0.40 \times \text{Keyword}) + (0.25 \times \text{Skills}) + (0.15 \times \text{Format}) + (0.20 \times \text{Impact})$$

| Pillar | Weight | Description |
| :--- | :---: | :--- |
| **Keyword Match** | **40%** | Blends TF-IDF cosine similarity between resume & JD with exact JD keyword overlap ratio. |
| **Skills Coverage** | **25%** | Percentage of technical and domain skills required in the JD that are matched in the resume. |
| **Formatting Completeness** | **15%** | Checks for Contact Information, Experience, Education, Skills, and Projects sections. |
| **Quantified Impact** | **20%** | Scored by density of measurable business metrics (%, $, multipliers) and strong action verbs (Spearheaded, Architected, Automated). |

---

## 🛡️ Error Handling Highlights
- **Scanned / Image-Only PDFs**: `parser.py` detects when a PDF lacks a digital text layer and alerts the user to upload a text-based document instead of failing silently.
- **Missing API Keys**: If no API key is configured, `llm.py` engages an intelligent rule-based heuristic extractor so developers and recruiters can still test the UI.
- **LLM Output Sanitization**: Strips markdown formatting blocks (````json ... ````) and verifies JSON schema keys with safe fallbacks.
- **Empty Inputs**: Handles zero-length files or empty job descriptions gracefully without division-by-zero errors.
