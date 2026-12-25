import streamlit as st
import joblib
import re
import numpy as np
import pandas as pd
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Resume Screener & ATS Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Modern UI ---
st.markdown("""
<style>
    /* Main Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #1E3A8A 0%, #4F46E5 50%, #7C3AED 100%);
        padding: 2rem 2.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(79, 70, 229, 0.25);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 700;
        color: white;
    }
    .hero-banner p {
        margin: 0.5rem 0 0 0;
        font-size: 1.02rem;
        opacity: 0.92;
        color: #E0E7FF;
    }

    /* Prediction Highlight Card */
    .result-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(5, 150, 105, 0.05));
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-left: 6px solid #10B981;
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        margin: 1rem 0 1.5rem 0;
    }
    .result-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #10B981;
        font-weight: 600;
        margin-bottom: 0.3rem;
    }
    .result-value {
        font-size: 1.9rem;
        font-weight: 800;
        margin: 0;
    }

    /* KPI Metric Cards */
    .kpi-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 14px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    }
    .kpi-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        opacity: 0.75;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }

    /* Skill Badges */
    .badge-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 0.6rem;
    }
    .skill-pill-match {
        background-color: rgba(16, 185, 129, 0.15);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.4);
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .skill-pill-miss {
        background-color: rgba(239, 68, 68, 0.15);
        color: #EF4444;
        border: 1px solid rgba(239, 68, 68, 0.4);
        padding: 5px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    /* Confidence Bar */
    .conf-row {
        margin-bottom: 0.9rem;
    }
    .conf-header {
        display: flex;
        justify-content: space-between;
        font-weight: 600;
        margin-bottom: 0.3rem;
        font-size: 0.95rem;
    }
    .conf-track {
        width: 100%;
        height: 12px;
        background: rgba(128, 128, 128, 0.2);
        border-radius: 8px;
        overflow: hidden;
    }
    .conf-fill {
        height: 100%;
        border-radius: 8px;
        background: linear-gradient(90deg, #4F46E5, #7C3AED);
    }

    /* Sidebar Stat Box */
    .sidebar-stat {
        background: rgba(79, 70, 229, 0.1);
        border: 1px solid rgba(79, 70, 229, 0.25);
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Load Saved Artifacts ---
@st.cache_resource
def load_artifacts():
    model = joblib.load("tuned_linear_svm_resume_classifier.pkl")
    tfidf = joblib.load("tfidf_vectorizer.pkl")
    le = joblib.load("label_encoder.pkl")
    return model, tfidf, le

model, tfidf, le = load_artifacts()

# --- Master Skill Bank (for JD Skill Extraction & Suggestions) ---
MASTER_SKILLS = [
    "python", "java", "c++", "c#", "javascript", "typescript", "sql", "mysql", "postgresql",
    "mongodb", "nosql", "html", "css", "react", "angular", "vue", "node.js", "django", "flask",
    "fastapi", "spring boot", "hibernate", "rest api", "microservices", "machine learning",
    "deep learning", "nlp", "natural language processing", "computer vision", "tensorflow",
    "keras", "pytorch", "scikit-learn", "pandas", "numpy", "matplotlib", "seaborn", "power bi",
    "tableau", "excel", "data analysis", "data visualization", "statistics", "etl", "hadoop",
    "spark", "pyspark", "hive", "kafka", "airflow", "aws", "azure", "gcp", "docker",
    "kubernetes", "jenkins", "terraform", "ansible", "linux", "git", "github", "ci/cd",
    "selenium", "appium", "jira", "manual testing", "automation testing", "junit", "testng",
    "sap", "abap", "blockchain", "solidity", "ethereum", "network security", "cybersecurity",
    "firewall", "siem", "figma", "photoshop", "ui/ux", "bootstrap", "recruitment",
    "talent acquisition", "payroll", "onboarding", "employee relations", "sales", "crm",
    "salesforce", "business analysis", "agile", "scrum", "project management", "pmp",
    "autocad", "solidworks", "matlab", "plc", "scada", "communication", "leadership"
]

# --- Helper Functions ---
def clean_resume(text):
    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'RT|cc', ' ', text)
    text = re.sub(r'#\S+', '', text)
    text = re.sub(r'@\S+', ' ', text)
    text = re.sub(r'[%s]' % re.escape(r"""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', text)
    text = re.sub(r'[^\x00-\x7f]', r' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip().lower()

def extract_text_from_file(uploaded_file):
    if uploaded_file.name.endswith(".pdf"):
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    elif uploaded_file.name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    return ""

def extract_skills(text):
    text_lower = text.lower()
    found = []
    for skill in MASTER_SKILLS:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(list(set(found)))

def get_resume_input(key_prefix):
    tab1, tab2 = st.tabs(["📂 Upload File (PDF / TXT)", "📝 Paste Resume Text"])
    resume_text = ""
    with tab1:
        uploaded_file = st.file_uploader(
            "Drag and drop your resume here", type=["pdf", "txt"], key=f"{key_prefix}_file"
        )
        if uploaded_file is not None:
            resume_text = extract_text_from_file(uploaded_file)
            st.success(f"✅ File loaded successfully: **{uploaded_file.name}**")
    with tab2:
        pasted_text = st.text_area(
            "Paste your resume text below", height=230, key=f"{key_prefix}_text",
            placeholder="Paste your skills, experience, projects, and education here..."
        )
        if pasted_text.strip():
            resume_text = pasted_text
    return resume_text

# --- Sidebar Navigation ---
with st.sidebar:
    st.markdown("## 📄 AI Resume Screener")
    st.caption("NLP-Powered Screening & ATS Engine")
    st.markdown("---")

    app_mode = st.radio(
        "🧭 Select Mode",
        ["🎯 Job Role Predictor", "📊 ATS Score & JD Matcher"]
    )

    st.markdown("---")
    st.markdown("### 🧠 Model Insights")
    st.markdown("""
    <div class="sidebar-stat"><b>Algorithm:</b> Tuned Linear SVM</div>
    <div class="sidebar-stat"><b>Test Accuracy:</b> 91.18%</div>
    <div class="sidebar-stat"><b>Weighted F1:</b> 88.94%</div>
    <div class="sidebar-stat"><b>Categories:</b> 25 Job Roles</div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Built by **Adesh Kumar Singh**")

# ==========================================
# MODE 1: JOB ROLE PREDICTOR
# ==========================================
if app_mode == "🎯 Job Role Predictor":
    st.markdown("""
    <div class="hero-banner">
        <h1>🎯 AI Job Role Predictor</h1>
        <p>Upload or paste any resume to instantly classify the best-fit job category across 25 industry roles using a Tuned Linear SVM.</p>
    </div>
    """, unsafe_allow_html=True)

    resume_text = get_resume_input("mode1")

    st.markdown("")
    if st.button("🚀 Predict Job Role", type="primary", use_container_width=True):
        if not resume_text.strip():
            st.warning("⚠️ Please upload a resume file or paste resume text first.")
        else:
            with st.spinner("Analyzing resume with NLP pipeline..."):
                cleaned = clean_resume(resume_text)
                vec = tfidf.transform([cleaned])

                # Top-1 Prediction
                pred_id = model.predict(vec)[0]
                predicted_role = le.inverse_transform([pred_id])[0]

                # Top-3 Roles using SVM decision_function scores
                scores = model.decision_function(vec)[0]
                top3_idx = np.argsort(scores)[::-1][:3]
                top3_roles = [le.inverse_transform([i])[0] for i in top3_idx]
                top3_scores = scores[top3_idx]

                # Convert raw SVM margins to relative softmax percentages
                exp_scores = np.exp((top3_scores - np.max(top3_scores)) * 2.5)
                rel_probs = (exp_scores / exp_scores.sum()) * 100

            # Result Highlight Card
            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Best-Fit Predicted Job Category</div>
                <div class="result-value">🏆 {predicted_role}</div>
            </div>
            """, unsafe_allow_html=True)

            # Top-3 Confidence Bars
            st.subheader("📈 Top-3 Closest Role Matches")
            for role, prob in zip(top3_roles, rel_probs):
                prob_rounded = round(float(prob), 2)
                st.markdown(f"""
                <div class="conf-row">
                    <div class="conf-header">
                        <span>{role}</span>
                        <span>{prob_rounded}%</span>
                    </div>
                    <div class="conf-track">
                        <div class="conf-fill" style="width: {prob_rounded}%;"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("")
            with st.expander("🔍 View Extracted & Cleaned Resume Text"):
                st.write(cleaned)

# ==========================================
# MODE 2: ATS SCORE & JD MATCHER
# ==========================================
elif app_mode == "📊 ATS Score & JD Matcher":
    st.markdown("""
    <div class="hero-banner">
        <h1>📊 ATS Score & Job Description Matcher</h1>
        <p>Evaluate your resume against a target Job Description using a 70% Skill Match + 30% TF-IDF Cosine Similarity engine.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.subheader("1️⃣ Your Resume")
        resume_text = get_resume_input("mode2")

    with col2:
        st.subheader("2️⃣ Target Job Description (JD)")
        jd_text = st.text_area(
            "Paste the Job Description below", height=295, key="jd_input",
            placeholder="Paste the full Job Description (requirements, responsibilities, skills)..."
        )

    st.markdown("")
    if st.button("⚡ Analyze ATS Match Score", type="primary", use_container_width=True):
        if not resume_text.strip() or not jd_text.strip():
            st.warning("⚠️ Please provide both your Resume and the Job Description.")
        else:
            with st.spinner("Calculating ATS Match Score & Skill Gaps..."):
                clean_res = clean_resume(resume_text)
                clean_jd = clean_resume(jd_text)

                # 1. Text Similarity Score (TF-IDF Cosine Similarity)
                ats_vec = TfidfVectorizer(stop_words="english")
                tfidf_matrix = ats_vec.fit_transform([clean_res, clean_jd])
                text_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100

                # 2. Skill Match Analysis
                jd_skills = extract_skills(jd_text)
                resume_skills = extract_skills(resume_text)

                matched_skills = [s for s in jd_skills if s in resume_skills]
                missing_skills = [s for s in jd_skills if s not in resume_skills]

                if len(jd_skills) > 0:
                    skill_score = (len(matched_skills) / len(jd_skills)) * 100
                    final_ats_score = round((0.7 * skill_score) + (0.3 * text_sim), 2)
                else:
                    skill_score = 0.0
                    final_ats_score = round(text_sim, 2)

            st.markdown("---")
            st.subheader("📋 ATS Analysis Report")

            # Score Color Logic
            if final_ats_score >= 75:
                score_color = "#10B981"
                verdict_type = "success"
                verdict_msg = "🔥 Strong Match! Your resume aligns very well with this Job Description."
            elif final_ats_score >= 50:
                score_color = "#F59E0B"
                verdict_type = "info"
                verdict_msg = "⚡ Moderate Match. Adding the missing skills below will significantly boost your score."
            else:
                score_color = "#EF4444"
                verdict_type = "error"
                verdict_msg = "⚠️ Low Match. Tailor your resume with key technical skills from the JD."

            # 3 KPI Cards
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">Overall ATS Score</div>
                    <div class="kpi-value" style="color: {score_color};">{final_ats_score}%</div>
                </div>
                """, unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">Skill Match (70% Wt)</div>
                    <div class="kpi-value" style="color: #4F46E5;">{round(skill_score, 1)}%</div>
                </div>
                """, unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">Context Similarity (30% Wt)</div>
                    <div class="kpi-value" style="color: #7C3AED;">{round(text_sim, 1)}%</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("")
            st.progress(min(int(final_ats_score), 100))

            if verdict_type == "success":
                st.success(verdict_msg)
            elif verdict_type == "info":
                st.info(verdict_msg)
            else:
                st.error(verdict_msg)

            st.markdown("")
            # Matched vs Missing Skills with Colored Badges
            sk_col1, sk_col2 = st.columns(2, gap="large")
            with sk_col1:
                st.markdown(f"#### ✅ Matched Skills ({len(matched_skills)})")
                if matched_skills:
                    badges_html = "".join([f'<span class="skill-pill-match">{s.upper()}</span>' for s in matched_skills])
                    st.markdown(f'<div class="badge-container">{badges_html}</div>', unsafe_allow_html=True)
                else:
                    st.write("No direct technical skill overlap detected.")

            with sk_col2:
                st.markdown(f"#### ❌ Missing Skills ({len(missing_skills)})")
                if missing_skills:
                    badges_html = "".join([f'<span class="skill-pill-miss">{s.upper()}</span>' for s in missing_skills])
                    st.markdown(f'<div class="badge-container">{badges_html}</div>', unsafe_allow_html=True)
                else:
                    st.success("🎉 Great! No major JD skills are missing from your resume.")
