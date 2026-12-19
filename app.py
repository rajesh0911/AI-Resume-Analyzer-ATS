"""
app.py - AI Resume Analyzer + ATS Streamlit Web Application

An end-to-end ATS (Applicant Tracking System) and AI-powered Resume Analyzer built with:
- Streamlit for the user interface
- Google Gemini API (via the modern google-genai SDK)
- pdfplumber & python-docx for document parsing
- scikit-learn TF-IDF for keyword matching and cosine similarity
- SQLite for persistent storage of resume analyses
"""

import os
import io
import json
import pandas as pd
import streamlit as st
from datetime import datetime

# Local application modules
import parser
import scorer
import llm
import db

# ==============================================================================
# 1. PAGE CONFIGURATION & STYLING
# ==============================================================================
st.set_page_config(
    page_title="AI Resume Analyzer + ATS",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern visual polish, metric cards, and badge pills
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .score-card {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
    }
    .metric-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
    }
    .pill-matched {
        display: inline-block;
        background-color: #DEF7EC;
        color: #03543F;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 3px 2px;
        border: 1px solid #BCF0DA;
    }
    .pill-missing {
        display: inline-block;
        background-color: #FDE8E8;
        color: #9B1C1C;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 3px 2px;
        border: 1px solid #F8B4B4;
    }
    .rewrite-card {
        background-color: #FFFFFF;
        border-left: 4px solid #3B82F6;
        border: 1px solid #E2E8F0;
        border-left-width: 5px;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 14px;
    }
    .fix-item {
        background-color: #F8FAFC;
        border-left: 4px solid #10B981;
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# 2. SAMPLE DATA FOR QUICK ONE-CLICK TESTING
# ==============================================================================
SAMPLE_JD_ML = """Senior Machine Learning Engineer
Job Summary:
We are seeking an experienced Machine Learning Engineer skilled in Python, PyTorch,
Docker, AWS, and Kubernetes. The ideal candidate will architect scalable REST APIs
with FastAPI, optimize CI/CD pipelines, and deploy LLMs and Generative AI applications
to high-throughput production environments.

Requirements:
- 4+ years software engineering experience in Python and PyTorch
- Proven experience with Docker containerization and Kubernetes orchestration
- Strong grasp of cloud architecture on AWS (EC2, S3, SageMaker)
- Solid foundation in data structures, algorithms, and microservices
- Track record of writing unit tests, monitoring MLOps, and optimizing latency"""

SAMPLE_JD_FULLSTACK = """Full Stack Software Engineer
Job Summary:
We are looking for a skilled Full Stack Developer proficient in React, TypeScript,
Node.js, and PostgreSQL. You will design responsive user interfaces, build secure
REST APIs, and collaborate in an Agile environment using Git, CI/CD, and Docker.

Requirements:
- 3+ years experience with React, JavaScript/TypeScript, and modern UI libraries
- Backend experience in Node.js, Express, and PostgreSQL
- Experience containerizing web applications with Docker and deploying to AWS
- Strong understanding of RESTful architecture, unit testing, and Git version control"""


# ==============================================================================
# 3. SIDEBAR: API KEY & SETTINGS
# ==============================================================================
st.sidebar.markdown("## ⚙️ Configuration")

# Check if environment variable is set
env_api_key = os.environ.get("GEMINI_API_KEY", "").strip()

if env_api_key:
    st.sidebar.success("🟢 `GEMINI_API_KEY` active (from Environment)")
    active_api_key = env_api_key
else:
    st.sidebar.info("💡 Set `GEMINI_API_KEY` in environment or enter below:")
    user_key_input = st.sidebar.text_input(
        "Gemini API Key",
        type="password",
        placeholder="AIzaSy...",
        help="Get a free key from Google AI Studio: https://aistudio.google.com/"
    )
    if user_key_input:
        active_api_key = user_key_input.strip()
        st.sidebar.success("Key set for current session!")
    else:
        active_api_key = None
        st.sidebar.warning("⚠️ No key detected. Local heuristic mode will be used.")

st.sidebar.markdown("---")

# Navigation radio
app_mode = st.sidebar.radio(
    "Navigation",
    ["🎯 Single Resume Analyzer", "👥 Recruiter Mode (Bulk)", "📊 History & Database"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
### 📌 About
**AI Resume Analyzer + ATS**
- **Score Breakdown:**
  - Keyword Match (TF-IDF): 40%
  - Skills Coverage: 25%
  - Formatting Completeness: 15%
  - Project Quantified Impact: 20%
- Powered by **Google Gemini** & **scikit-learn**
""")


# ==============================================================================
# 4. TAB 1: SINGLE RESUME ANALYZER
# ==============================================================================
if app_mode == "🎯 Single Resume Analyzer":
    st.markdown('<div class="main-title">🎯 AI Resume Analyzer + ATS</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Upload a resume, paste a target Job Description, and get instant ATS diagnostics with AI feedback.</div>', unsafe_allow_html=True)

    col_input_left, col_input_right = st.columns([1, 1], gap="medium")

    with col_input_left:
        st.subheader("1. Upload Resume")
        uploaded_file = st.file_uploader(
            "Choose a PDF or DOCX file",
            type=["pdf", "docx"],
            help="Upload a standard digital resume in PDF or Word DOCX format."
        )

        # Quick sample loader buttons for convenience
        st.caption("Or test with pre-built sample files:")
        c1, c2 = st.columns(2)
        use_sample_david = c1.button("📄 Load Sample (PDF)", help="Sample ML Engineer PDF")
        use_sample_sarah = c2.button("📝 Load Sample (DOCX)", help="Sample Cloud Engineer DOCX")

    with col_input_right:
        st.subheader("2. Target Job Description")

        # Quick template loaders
        jd_temp_col1, jd_temp_col2 = st.columns(2)
        if jd_temp_col1.button("📋 Template: ML Engineer"):
            st.session_state["jd_input"] = SAMPLE_JD_ML
            st.session_state["job_title_input"] = "Senior Machine Learning Engineer"
        if jd_temp_col2.button("📋 Template: Full Stack"):
            st.session_state["jd_input"] = SAMPLE_JD_FULLSTACK
            st.session_state["job_title_input"] = "Full Stack Software Engineer"

        job_title = st.text_input(
            "Job Title (Optional)",
            value=st.session_state.get("job_title_input", ""),
            placeholder="e.g. Senior Machine Learning Engineer"
        )
        job_description = st.text_area(
            "Paste the complete Job Description",
            value=st.session_state.get("jd_input", ""),
            height=200,
            placeholder="Paste requirements, responsibilities, and required skills here..."
        )

    # Trigger analysis button
    analyze_button = st.button("🚀 Analyze Resume with AI & ATS", type="primary", use_container_width=True)

    # Determine file to process
    file_to_process = uploaded_file
    file_display_name = uploaded_file.name if uploaded_file else ""

    if use_sample_david:
        sample_path = os.path.join(os.path.dirname(__file__), "samples", "sample_resume_david.pdf")
        if os.path.exists(sample_path):
            file_to_process = sample_path
            file_display_name = "sample_resume_david.pdf"
            if not job_description:
                job_description = SAMPLE_JD_ML
                job_title = "Senior Machine Learning Engineer"
            analyze_button = True

    if use_sample_sarah:
        sample_path = os.path.join(os.path.dirname(__file__), "samples", "sample_resume_sarah.docx")
        if os.path.exists(sample_path):
            file_to_process = sample_path
            file_display_name = "sample_resume_sarah.docx"
            if not job_description:
                job_description = SAMPLE_JD_ML
                job_title = "Senior Machine Learning Engineer"
            analyze_button = True

    if analyze_button:
        if not file_to_process:
            st.error("⚠️ Please upload a resume file (PDF or DOCX) to begin analysis.")
        elif not job_description.strip():
            st.error("⚠️ Please paste a Job Description to compare against.")
        else:
            with st.spinner("⏳ Extracting text, analyzing ATS keyword match, and generating AI insights..."):
                # Step 1: Text extraction & Scanned PDF handling
                try:
                    resume_text = parser.extract_text(file_to_process)
                except parser.ScannedOrEmptyPDFError as scan_err:
                    st.error(f"❌ **Scanned/Empty PDF Error**: {str(scan_err)}")
                    st.info("💡 **Tip**: ATS scanners cannot read flat images or scans. Export your resume from Word, Google Docs, or LaTeX directly as a searchable PDF.")
                    st.stop()
                except parser.ResumeParsingError as parse_err:
                    st.error(f"❌ **File Reading Error**: {str(parse_err)}")
                    st.stop()

                # Step 2: LLM Structured Parsing (with fallback)
                parsed_resume = llm.parse_resume_with_llm(resume_text, api_key=active_api_key)

                # Step 3: ATS Score Calculation & Keyword Analysis
                ats_results = scorer.calculate_ats_score(resume_text, job_description, parsed_resume)

                # Step 4: LLM Feedback Generation
                feedback = llm.generate_feedback_with_llm(
                    resume_text, job_description, parsed_resume, ats_results, api_key=active_api_key
                )

                # Step 5: Save Analysis to SQLite database
                candidate_name = parsed_resume.get("name", "Candidate")
                candidate_email = parsed_resume.get("email", "")
                db.save_analysis(
                    candidate_name=candidate_name,
                    email=candidate_email,
                    file_name=file_display_name or "uploaded_resume",
                    job_title=job_title or "Target Role",
                    job_description=job_description,
                    ats_breakdown=ats_results,
                    parsed_resume=parsed_resume,
                    llm_feedback=feedback
                )

            # Inform user if running in fallback mode
            if "_api_error" in parsed_resume or not active_api_key:
                st.info("ℹ️ *Running in intelligent local analysis mode. To enable full Gemini AI explanations, supply a valid GEMINI_API_KEY in the sidebar.*")

            st.success("✅ Analysis Complete!")

            # ------------------------------------------------------------------
            # SECTION 1: OVERALL ATS SCORE & BREAKDOWN METRICS
            # ------------------------------------------------------------------
            st.markdown("---")
            st.subheader("📊 ATS Overall Score & Breakdown")

            total_score = ats_results["total_score"]
            breakdown = ats_results["breakdown"]

            # Visual gauge / highlight
            score_col, m1, m2, m3, m4 = st.columns([1.4, 1, 1, 1, 1])

            with score_col:
                if total_score >= 80:
                    badge_label = "🟢 High Match (Interview Ready)"
                    score_color = "#10B981"
                elif total_score >= 60:
                    badge_label = "🟡 Moderate Match (Needs Tuning)"
                    score_color = "#F59E0B"
                else:
                    badge_label = "🔴 Low Match (Needs Optimization)"
                    score_color = "#EF4444"

                st.markdown(f"""
                <div style="background-color: white; border: 2px solid {score_color}; border-radius: 12px; padding: 18px; text-align: center;">
                    <div style="font-size: 0.9rem; font-weight: 600; color: #64748B;">OVERALL ATS SCORE</div>
                    <div style="font-size: 3.2rem; font-weight: 800; color: {score_color}; line-height: 1.1;">{total_score}<span style="font-size: 1.4rem; color: #94A3B8;">/100</span></div>
                    <div style="font-size: 0.85rem; font-weight: 600; color: {score_color}; margin-top: 4px;">{badge_label}</div>
                </div>
                """, unsafe_allow_html=True)

            with m1:
                kw = breakdown["keyword_match"]
                st.markdown(f"""
                <div class="metric-box">
                    <div style="font-size: 0.8rem; font-weight: 600; color: #64748B;">KEYWORD MATCH (40%)</div>
                    <div style="font-size: 1.8rem; font-weight: 700; color: #1E293B;">{kw['score']}%</div>
                    <div style="font-size: 0.8rem; color: #0284C7;">+{kw['weighted_score']} pts</div>
                </div>
                """, unsafe_allow_html=True)

            with m2:
                sk = breakdown["skills_coverage"]
                st.markdown(f"""
                <div class="metric-box">
                    <div style="font-size: 0.8rem; font-weight: 600; color: #64748B;">SKILLS COVERAGE (25%)</div>
                    <div style="font-size: 1.8rem; font-weight: 700; color: #1E293B;">{sk['score']}%</div>
                    <div style="font-size: 0.8rem; color: #0284C7;">+{sk['weighted_score']} pts</div>
                </div>
                """, unsafe_allow_html=True)

            with m3:
                fmt = breakdown["formatting"]
                st.markdown(f"""
                <div class="metric-box">
                    <div style="font-size: 0.8rem; font-weight: 600; color: #64748B;">FORMATTING (15%)</div>
                    <div style="font-size: 1.8rem; font-weight: 700; color: #1E293B;">{fmt['score']}%</div>
                    <div style="font-size: 0.8rem; color: #0284C7;">+{fmt['weighted_score']} pts</div>
                </div>
                """, unsafe_allow_html=True)

            with m4:
                imp = breakdown["quantified_impact"]
                st.markdown(f"""
                <div class="metric-box">
                    <div style="font-size: 0.8rem; font-weight: 600; color: #64748B;">QUANTIFIED IMPACT (20%)</div>
                    <div style="font-size: 1.8rem; font-weight: 700; color: #1E293B;">{imp['score']}%</div>
                    <div style="font-size: 0.8rem; color: #0284C7;">+{imp['weighted_score']} pts</div>
                </div>
                """, unsafe_allow_html=True)

            # ------------------------------------------------------------------
            # SECTION 2: MATCHED & MISSING KEYWORDS
            # ------------------------------------------------------------------
            st.markdown("---")
            st.subheader("🔑 Keyword & Skill Alignment")

            col_kw1, col_kw2 = st.columns(2)

            with col_kw1:
                st.markdown("#### ✅ Matched Keywords & Skills")
                matched_all = sorted(list(set(ats_results["matched_keywords"] + ats_results["matched_skills"])))
                if matched_all:
                    pills_html = "".join([f'<span class="pill-matched">✓ {kw}</span>' for kw in matched_all])
                    st.markdown(pills_html, unsafe_allow_html=True)
                else:
                    st.write("No direct keyword matches found. Consider tailoring your resume vocabulary.")

            with col_kw2:
                st.markdown("#### ❌ Missing Keywords from Job Description")
                missing_all = sorted(list(set(ats_results["missing_keywords"] + ats_results["missing_skills"])))
                if missing_all:
                    pills_html = "".join([f'<span class="pill-missing">✕ {kw}</span>' for kw in missing_all])
                    st.markdown(pills_html, unsafe_allow_html=True)
                else:
                    st.success("Outstanding! All major keywords from the job description are present in your resume.")

            # ------------------------------------------------------------------
            # SECTION 3: LLM ACTIONABLE FEEDBACK & BULLET REWRITES
            # ------------------------------------------------------------------
            st.markdown("---")
            st.subheader("🤖 AI Executive Feedback & Optimizations")

            tab_fixes, tab_rewrites, tab_grammar = st.tabs([
                "💡 Top 5 Fixes", "✍️ Weak Bullet Points Rewritten", "🔍 Grammar & Clarity"
            ])

            with tab_fixes:
                top_fixes = feedback.get("top_5_fixes", [])
                if top_fixes:
                    for idx, fix in enumerate(top_fixes, start=1):
                        st.markdown(f"""
                        <div class="fix-item">
                            <strong>#{idx}:</strong> {fix}
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No critical structural fixes needed!")

            with tab_rewrites:
                st.caption("Weak or passive bullet points rewritten using Google's X-Y-Z formula (Accomplished [X] as measured by [Y] by doing [Z]):")
                rewrites = feedback.get("weak_bullet_rewrites", [])
                if rewrites:
                    for item in rewrites:
                        orig = item.get("original", "")
                        rewritten = item.get("rewritten", "")
                        reason = item.get("reason", "")
                        st.markdown(f"""
                        <div class="rewrite-card">
                            <div style="color: #EF4444; font-size: 0.9rem; font-weight: 600;">❌ BEFORE (Passive / Weak):</div>
                            <div style="font-style: italic; color: #475569; margin-bottom: 8px;">"{orig}"</div>
                            <div style="color: #10B981; font-size: 0.9rem; font-weight: 600;">✅ AFTER (Action-Oriented & Quantified):</div>
                            <div style="font-weight: 500; color: #1E293B; margin-bottom: 8px;">"{rewritten}"</div>
                            <div style="color: #64748B; font-size: 0.85rem;"><strong>Why this helps:</strong> {reason}</div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.write("Your bullet points already feature strong action verbs and quantified impact.")

            with tab_grammar:
                grammar_issues = feedback.get("grammar_issues", [])
                if grammar_issues:
                    for g in grammar_issues:
                        st.markdown(f"- {g}")
                else:
                    st.success("No grammar or phrasing issues detected.")

            # ------------------------------------------------------------------
            # SECTION 4: PARSED CANDIDATE PROFILE (STRICT JSON INSPECTION)
            # ------------------------------------------------------------------
            st.markdown("---")
            with st.expander("👤 View Extracted Resume Profile (Structured JSON)"):
                st.json(parsed_resume)

            # Download Analysis Report
            report_summary = {
                "candidate": candidate_name,
                "email": candidate_email,
                "job_title": job_title,
                "ats_score": total_score,
                "breakdown": breakdown,
                "matched_keywords": ats_results["matched_keywords"],
                "missing_keywords": ats_results["missing_keywords"],
                "feedback": feedback
            }
            st.download_button(
                "📥 Download Analysis Report (JSON)",
                data=json.dumps(report_summary, indent=2),
                file_name=f"ats_report_{candidate_name.replace(' ', '_')}.json",
                mime="application/json"
            )


# ==============================================================================
# 5. TAB 2: RECRUITER MODE (BULK RANKING & CSV EXPORT)
# ==============================================================================
elif app_mode == "👥 Recruiter Mode (Bulk)":
    st.markdown('<div class="main-title">👥 Recruiter Mode: Bulk Resume Ranking</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Upload multiple resumes at once to rank candidates against a single Job Description, and export the leaderboard to CSV.</div>', unsafe_allow_html=True)

    col_rec_jd, col_rec_files = st.columns([1, 1], gap="medium")

    with col_rec_jd:
        st.subheader("1. Target Job Description")
        rec_job_title = st.text_input("Target Role", value="Machine Learning Engineer")
        rec_jd = st.text_area("Job Description", value=SAMPLE_JD_ML, height=220)

    with col_rec_files:
        st.subheader("2. Upload Candidate Resumes")
        rec_files = st.file_uploader(
            "Select multiple PDF / DOCX resumes",
            type=["pdf", "docx"],
            accept_multiple_files=True
        )

        st.caption("Or test with pre-packaged resumes in the project:")
        if st.button("📁 Load Sample Resumes for Ranking"):
            sample_folder = os.path.join(os.path.dirname(__file__), "samples")
            sample_list = []
            for fname in ["sample_resume_david.pdf", "sample_resume_sarah.docx"]:
                fpath = os.path.join(sample_folder, fname)
                if os.path.exists(fpath):
                    sample_list.append(fpath)
            st.session_state["recruiter_sample_files"] = sample_list
            st.success(f"Loaded {len(sample_list)} sample candidates ready to rank!")

    start_ranking = st.button("🏆 Rank All Candidates Against Job Description", type="primary", use_container_width=True)

    # Determine files to process
    batch_files = rec_files or st.session_state.get("recruiter_sample_files", [])

    if start_ranking:
        if not batch_files:
            st.error("⚠️ Please upload at least one resume or load the sample candidates.")
        elif not rec_jd.strip():
            st.error("⚠️ Please supply a target Job Description.")
        else:
            results_list = []
            progress_bar = st.progress(0)
            status_text = st.empty()

            total_resumes = len(batch_files)

            for idx, candidate_file in enumerate(batch_files):
                file_name = getattr(candidate_file, "name", os.path.basename(str(candidate_file)))
                status_text.text(f"Processing ({idx+1}/{total_resumes}): {file_name}...")

                try:
                    text = parser.extract_text(candidate_file)
                    parsed = llm.parse_resume_with_llm(text, api_key=active_api_key)
                    scores = scorer.calculate_ats_score(text, rec_jd, parsed)
                    feedback = llm.generate_feedback_with_llm(text, rec_jd, parsed, scores, api_key=active_api_key)

                    # Save to database
                    name = parsed.get("name", file_name)
                    email = parsed.get("email", "")
                    db.save_analysis(
                        candidate_name=name,
                        email=email,
                        file_name=file_name,
                        job_title=rec_job_title,
                        job_description=rec_jd,
                        ats_breakdown=scores,
                        parsed_resume=parsed,
                        llm_feedback=feedback
                    )

                    sub = scores["breakdown"]
                    results_list.append({
                        "File Name": file_name,
                        "Candidate Name": name,
                        "Email": email,
                        "Overall ATS Score": scores["total_score"],
                        "Keyword Match %": sub["keyword_match"]["score"],
                        "Skills Coverage %": sub["skills_coverage"]["score"],
                        "Impact %": sub["quantified_impact"]["score"],
                        "Formatting %": sub["formatting"]["score"],
                        "Top Skills": ", ".join(parsed.get("skills", [])[:5]),
                        "Missing Key Skills": ", ".join(scores["missing_skills"][:4]),
                        "_raw_scores": scores,
                        "_raw_parsed": parsed
                    })

                except parser.ScannedOrEmptyPDFError as e:
                    results_list.append({
                        "File Name": file_name,
                        "Candidate Name": "SCANNED / UNREADABLE",
                        "Email": "N/A",
                        "Overall ATS Score": 0.0,
                        "Keyword Match %": 0.0,
                        "Skills Coverage %": 0.0,
                        "Impact %": 0.0,
                        "Formatting %": 0.0,
                        "Top Skills": "N/A",
                        "Missing Key Skills": "Unreadable document",
                        "_raw_scores": {},
                        "_raw_parsed": {}
                    })
                except Exception as e:
                    st.warning(f"Could not process {file_name}: {str(e)}")

                progress_bar.progress((idx + 1) / total_resumes)

            status_text.text("✅ Ranking complete!")

            if results_list:
                df = pd.DataFrame(results_list)
                # Sort descending by ATS Score
                df = df.sort_values(by="Overall ATS Score", ascending=False).reset_index(drop=True)
                df.insert(0, "Rank", range(1, len(df) + 1))

                st.markdown("---")
                st.subheader("🏆 Candidate Leaderboard")

                # Display table without internal raw dictionary fields
                display_cols = [
                    "Rank", "Candidate Name", "Overall ATS Score", "Keyword Match %",
                    "Skills Coverage %", "Impact %", "Top Skills", "Missing Key Skills", "Email", "File Name"
                ]
                st.dataframe(df[display_cols], use_container_width=True, hide_index=True)

                # Export to CSV
                csv_data = df[display_cols].to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Export Leaderboard to CSV",
                    data=csv_data,
                    file_name=f"recruiter_leaderboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    type="primary"
                )


# ==============================================================================
# 6. TAB 3: HISTORY & DATABASE PAGE
# ==============================================================================
elif app_mode == "📊 History & Database":
    st.markdown('<div class="main-title">📊 Analysis History & Database</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Every analyzed resume is securely stored in a local SQLite database (`resume_ats.db`).</div>', unsafe_allow_html=True)

    records = db.get_all_analyses()

    if not records:
        st.info("No resume analyses have been saved yet. Analyze a resume in Tab 1 or Tab 2 to populate history!")
    else:
        # Overview Metrics
        total_records = len(records)
        avg_score = round(sum(r["ats_score"] for r in records) / total_records, 1)
        top_score = max(r["ats_score"] for r in records)

        h1, h2, h3 = st.columns(3)
        h1.metric("Total Resumes Analyzed", total_records)
        h2.metric("Average ATS Score", f"{avg_score} / 100")
        h3.metric("Highest ATS Score", f"{top_score} / 100")

        st.markdown("---")

        # Search filter
        search_query = st.text_input("🔍 Search history by Candidate Name, Job Title, or File Name:", "")

        filtered = [
            r for r in records
            if search_query.lower() in (r.get("candidate_name") or "").lower()
            or search_query.lower() in (r.get("job_title") or "").lower()
            or search_query.lower() in (r.get("file_name") or "").lower()
        ]

        # Convert to display DataFrame
        table_rows = []
        for r in filtered:
            table_rows.append({
                "ID": r["id"],
                "Date": r["timestamp"],
                "Candidate": r["candidate_name"] or "Unknown",
                "Job Title": r["job_title"] or "N/A",
                "ATS Score": r["ats_score"],
                "Keyword %": r["keyword_score"],
                "Skills %": r["skills_score"],
                "Impact %": r["impact_score"],
                "File": r["file_name"]
            })

        df_history = pd.DataFrame(table_rows)
        st.dataframe(df_history, use_container_width=True, hide_index=True)

        col_dl, col_del = st.columns([1, 1])
        with col_dl:
            csv_history = df_history.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Export Entire History to CSV",
                data=csv_history,
                file_name="ats_analysis_history.csv",
                mime="text/csv"
            )

        with col_del:
            if st.button("🗑️ Clear All History", type="secondary"):
                db.clear_all_analyses()
                st.success("History cleared!")
                st.rerun()

        # Drilldown inspection
        st.markdown("---")
        st.subheader("🔍 Inspect Detailed Report")
        selected_id = st.selectbox(
            "Select an analysis ID to view full diagnostic report:",
            [r["id"] for r in filtered],
            format_func=lambda x: f"ID #{x} - {next((r['candidate_name'] for r in filtered if r['id'] == x), 'Candidate')} ({next((r['ats_score'] for r in filtered if r['id'] == x), 0)} pts)"
        )

        if selected_id:
            record_detail = db.get_analysis_by_id(selected_id)
            if record_detail:
                with st.expander("📄 View Diagnostic Breakdown & AI Feedback", expanded=True):
                    d1, d2 = st.columns(2)
                    with d1:
                        st.markdown(f"**Candidate:** {record_detail['candidate_name']}")
                        st.markdown(f"**Email:** {record_detail['email']}")
                        st.markdown(f"**File:** {record_detail['file_name']}")
                        st.markdown(f"**Target Role:** {record_detail['job_title']}")
                        st.metric("Total ATS Score", f"{record_detail['ats_score']} / 100")
                    with d2:
                        st.markdown("**Sub-Score Breakdown:**")
                        st.write(f"- Keyword Match (40%): {record_detail['keyword_score']}%")
                        st.write(f"- Skills Coverage (25%): {record_detail['skills_score']}%")
                        st.write(f"- Formatting (15%): {record_detail['format_score']}%")
                        st.write(f"- Quantified Impact (20%): {record_detail['impact_score']}%")

                    st.markdown("#### Matched vs Missing Keywords")
                    m_kw = record_detail.get("matched_keywords", [])
                    st.write("**Matched:**", ", ".join(m_kw) if m_kw else "None")
                    mis_kw = record_detail.get("missing_keywords", [])
                    st.write("**Missing:**", ", ".join(mis_kw) if mis_kw else "None")

                    st.markdown("#### Saved AI Recommendations")
                    fb = record_detail.get("llm_feedback", {})
                    for fix in fb.get("top_5_fixes", []):
                        st.markdown(f"- {fix}")
