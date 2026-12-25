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

# --- Custom CSS: Modern Light SaaS Theme (Emerald & Slate) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    /* Global Font & Light Background */
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif !important;
    }

    [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 10% 10%, #ECFDF5 0%, #F8FAFC 45%, #F1F5F9 100%) !important;
        color: #0F172A !important;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    [data-testid="stSidebar"] * {
        color: #1E293B !important;
    }

    /* Force readable dark text on main container */
    [data-testid="stAppViewContainer"] h1,
    [data-testid="stAppViewContainer"] h2,
    [data-testid="stAppViewContainer"] h3,
    [data-testid="stAppViewContainer"] h4,
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] label,
    [data-testid="stAppViewContainer"] span {
        color: #0F172A;
    }

    /* Clean White Hero Card */
    .hero-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 5px solid #0D9488;
        padding: 2rem 2.4rem;
        border-radius: 18px;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05);
    }
    .hero-pill {
        display: inline-block;
        background: #CCFBF1;
        color: #0F766E !important;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        padding: 4px 12px;
        border-radius: 20px;
        margin-bottom: 0.7rem;
    }
    .hero-title {
        margin: 0;
        font-size: 2.15rem;
        font-weight: 800;
        color: #0F172A !important;
        letter-spacing: -0.5px;
    }
    .hero-subtitle {
        margin: 0.5rem 0 0 0;
        font-size: 1rem;
        color: #475569 !important;
        line-height: 1.5;
    }

    /* Primary Button Upgrade */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #0D9488 0%, #059669 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.7rem 1.5rem !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
        box-shadow: 0 6px 18px rgba(13, 148, 136, 0.28) !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(13, 148, 136, 0.38) !important;
    }
    div.stButton > button[kind="primary"] p {
        color: #FFFFFF !important;
    }

    /* Text Area & File Uploader */
    textarea, [data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 12px !important;
    }

    /* Fix "Browse files" Button inside File Uploader */
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #0D9488 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.45rem 1.1rem !important;
    }
    [data-testid="stFileUploaderDropzone"] button * {
        color: #FFFFFF !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: #0F766E !important;
    }

    /* Fix Uploader Instructions, Uploaded File Chip & Expander */
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzoneInstructions"] span {
        color: #475569 !important;
    }
    [data-testid="stFileUploaderFile"] * {
        color: #0F172A !important;
    }
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary * {
        color: #0F172A !important;
    }
    textarea::placeholder {
        color: #94A3B8 !important;
    }

    /* Prediction Highlight Card */
    .result-card {
        background: linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 100%);
        border: 1px solid #A7F3D0;
        border-left: 6px solid #059669;
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin: 1rem 0 1.6rem 0;
        box-shadow: 0 8px 24px rgba(5, 150, 105, 0.08);
    }
    .result-label {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #059669 !important;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .result-value {
        font-size: 2rem;
        font-weight: 800;
        color: #0F172A !important;
        margin: 0;
    }

    /* KPI Metric Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.4rem;
        text-align: center;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
    }
    .kpi-title {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        color: #64748B !important;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0;
    }

    /* Confidence Progress Bars */
    .conf-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.5rem 1.8rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
    }
    .conf-row {
        margin-bottom: 1rem;
    }
    .conf-row:last-child {
        margin-bottom: 0;
    }
    .conf-header {
        display: flex;
        justify-content: space-between;
        font-weight: 700;
        margin-bottom: 0.35rem;
        font-size: 0.95rem;
        color: #1E293B !important;
    }
    .conf-track {
        width: 100%;
        height: 12px;
        background: #E2E8F0;
        border-radius: 10px;
        overflow: hidden;
    }
    .conf-fill {
        height: 100%;
        border-radius: 10px;
        background: linear-gradient(90deg, #0D9488, #10B981);
    }

    /* Skill Pills */
    .skill-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.4rem;
        box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
    }
    .badge-container {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 0.8rem;
    }
    .skill-pill-match {
        background-color: #DCFCE7;
        color: #166534 !important;
        border: 1px solid #86EFAC;
        padding: 5px 13px;
        border-radius: 20px;
        font-size: 0.83rem;
        font-weight: 700;
    }
    .skill-pill-miss {
        background-color: #FEE2E2;
        color: #991B1B !important;
        border: 1px solid #FCA5A5;
        padding: 5px 13px;
        border-radius: 20px;
        font-size: 0.83rem;
        font-weight: 700;
    }

    /* Sidebar Stat Pill */
    .sidebar-stat {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0D9488;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.88rem;
        color: #1E293B !important;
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

# --- Master Skill Bank ---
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
            st.success(f"✅ File loaded: **{uploaded_file.name}**")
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
    st.caption("Smart NLP Screening & ATS Engine")
    st.markdown("---")

    app_mode = st.radio(
        "🧭 Choose Mode",
        ["🎯 Job Role Predictor", "📊 ATS Score & JD Matcher"]
    )

    st.markdown("---")
    st.markdown("### 🧠 Model Specs")
    st.markdown("""
    <div class="sidebar-stat"><b>Algorithm:</b> Tuned Linear SVM</div>
    <div class="sidebar-stat"><b>Test Accuracy:</b> 91.18%</div>
    <div class="sidebar-stat"><b>Weighted F1:</b> 88.94%</div>
    <div class="sidebar-stat"><b>Job Roles:</b> 25 Categories</div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Developed by **Adesh Kumar Singh**")

# ==========================================
# MODE 1: JOB ROLE PREDICTOR
# ==========================================
if app_mode == "🎯 Job Role Predictor":
    st.markdown("""
    <div class="hero-card">
        <span class="hero-pill">NLP Classification Engine</span>
        <h1 class="hero-title">🎯 AI Job Role Predictor</h1>
        <p class="hero-subtitle">Upload or paste any resume to classify the best-fit job category across 25 industry roles using a Tuned Linear SVM model.</p>
    </div>
    """, unsafe_allow_html=True)

    resume_text = get_resume_input("mode1")

    st.markdown("")
    if st.button("🚀 Predict Best-Fit Job Role", type="primary", use_container_width=True):
        if not resume_text.strip():
            st.warning("⚠️ Please upload a resume file or paste resume text first.")
        else:
            with st.spinner("Analyzing resume with NLP pipeline..."):
                cleaned = clean_resume(resume_text)
                vec = tfidf.transform([cleaned])

                pred_id = model.predict(vec)[0]
                predicted_role = le.inverse_transform([pred_id])[0]

                scores = model.decision_function(vec)[0]
                top3_idx = np.argsort(scores)[::-1][:3]
                top3_roles = [le.inverse_transform([i])[0] for i in top3_idx]
                top3_scores = scores[top3_idx]

                exp_scores = np.exp((top3_scores - np.max(top3_scores)) * 2.5)
                rel_probs = (exp_scores / exp_scores.sum()) * 100

            st.markdown(f"""
            <div class="result-card">
                <div class="result-label">Best-Fit Predicted Category</div>
                <div class="result-value">🏆 {predicted_role}</div>
            </div>
            """, unsafe_allow_html=True)

            st.subheader("📈 Top-3 Closest Role Matches")
            bars_html = ""
            for role, prob in zip(top3_roles, rel_probs):
                prob_rounded = round(float(prob), 2)
                bars_html += f"""
                <div class="conf-row">
                    <div class="conf-header">
                        <span>{role}</span>
                        <span>{prob_rounded}%</span>
                    </div>
                    <div class="conf-track">
                        <div class="conf-fill" style="width: {prob_rounded}%;"></div>
                    </div>
                </div>
                """
            st.markdown(f'<div class="conf-card">{bars_html}</div>', unsafe_allow_html=True)

            st.markdown("")
            with st.expander("🔍 View Extracted & Cleaned Resume Text"):
                st.write(cleaned)

# ==========================================
# MODE 2: ATS SCORE & JD MATCHER
# ==========================================
elif app_mode == "📊 ATS Score & JD Matcher":
    st.markdown("""
    <div class="hero-card">
        <span class="hero-pill">70% Skill Match + 30% Cosine Similarity</span>
        <h1 class="hero-title">📊 ATS Score & JD Matcher</h1>
        <p class="hero-subtitle">Compare your resume directly against a target Job Description to calculate your ATS Match Score and uncover missing skills.</p>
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
    if st.button("⚡ Calculate ATS Match Score", type="primary", use_container_width=True):
        if not resume_text.strip() or not jd_text.strip():
            st.warning("⚠️ Please provide both your Resume and the Job Description.")
        else:
            with st.spinner("Calculating ATS Match Score & Skill Gaps..."):
                clean_res = clean_resume(resume_text)
                clean_jd = clean_resume(jd_text)

                ats_vec = TfidfVectorizer(stop_words="english")
                tfidf_matrix = ats_vec.fit_transform([clean_res, clean_jd])
                text_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100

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

            if final_ats_score >= 75:
                score_color = "#059669"
                verdict_type = "success"
                verdict_msg = "🔥 Strong Match! Your resume aligns very well with this Job Description."
            elif final_ats_score >= 50:
                score_color = "#D97706"
                verdict_type = "info"
                verdict_msg = "⚡ Moderate Match. Adding the missing skills below will significantly boost your score."
            else:
                score_color = "#DC2626"
                verdict_type = "error"
                verdict_msg = "⚠️ Low Match. Tailor your resume with key technical skills from the JD."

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
                    <div class="kpi-value" style="color: #0D9488;">{round(skill_score, 1)}%</div>
                </div>
                """, unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="kpi-card">
                    <div class="kpi-title">Context Similarity (30% Wt)</div>
                    <div class="kpi-value" style="color: #0284C7;">{round(text_sim, 1)}%</div>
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
            sk_col1, sk_col2 = st.columns(2, gap="large")
            with sk_col1:
                if matched_skills:
                    badges_html = "".join([f'<span class="skill-pill-match">{s.upper()}</span>' for s in matched_skills])
                    st.markdown(f"""
                    <div class="skill-box">
                        <h4 style="margin-top:0;">✅ Matched Skills ({len(matched_skills)})</h4>
                        <div class="badge-container">{badges_html}</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="skill-box">
                        <h4 style="margin-top:0;">✅ Matched Skills (0)</h4>
                        <p>No direct technical skill overlap detected.</p>
                    </div>
                    """, unsafe_allow_html=True)

            with sk_col2:
                if missing_skills:
                    badges_html = "".join([f'<span class="skill-pill-miss">{s.upper()}</span>' for s in missing_skills])
                    st.markdown(f"""
                    <div class="skill-box">
                        <h4 style="margin-top:0;">❌ Missing Skills ({len(missing_skills)})</h4>
                        <div class="badge-container">{badges_html}</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="skill-box">
                        <h4 style="margin-top:0;">🎉 Missing Skills (0)</h4>
                        <p style="color:#059669; font-weight:600;">Great! No major JD skills are missing from your resume.</p>
                    </div>
                    """, unsafe_allow_html=True)
