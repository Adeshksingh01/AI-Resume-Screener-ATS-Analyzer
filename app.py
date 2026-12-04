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
    layout="wide"
)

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
    tab1, tab2 = st.tabs(["Upload Resume (PDF / TXT)", "Paste Resume Text"])
    resume_text = ""
    with tab1:
        uploaded_file = st.file_uploader(
            "Upload your resume", type=["pdf", "txt"], key=f"{key_prefix}_file"
        )
        if uploaded_file is not None:
            resume_text = extract_text_from_file(uploaded_file)
            st.success(f"File loaded: {uploaded_file.name}")
    with tab2:
        pasted_text = st.text_area(
            "Paste your resume text here", height=220, key=f"{key_prefix}_text"
        )
        if pasted_text.strip():
            resume_text = pasted_text
    return resume_text

# --- Sidebar Navigation ---
st.sidebar.title("AI Resume Screener")
st.sidebar.markdown("Select what you want to do:")

app_mode = st.sidebar.radio(
    "Choose Mode:",
    ["1. Job Role Predictor", "2. ATS Score & JD Matcher"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("Model Info")
st.sidebar.markdown(
    """
    - **Algorithm:** Tuned Linear SVM
    - **Test Accuracy:** 91.18%
    - **Weighted F1-Score:** 88.94%
    - **Job Categories:** 25 Roles
    """
)

# ==========================================
# MODE 1: JOB ROLE PREDICTOR
# ==========================================
if app_mode == "1. Job Role Predictor":
    st.title("Job Role Predictor")
    st.write("Upload or paste your resume to predict the best-fit job category using our Tuned Linear SVM model.")

    resume_text = get_resume_input("mode1")

    if st.button("Predict Job Role", type="primary"):
        if not resume_text.strip():
            st.warning("Please upload a resume file or paste resume text first.")
        else:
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

            # Convert raw SVM margins to relative softmax percentages for visualization
            exp_scores = np.exp((top3_scores - np.max(top3_scores)) * 2.5)
            rel_probs = (exp_scores / exp_scores.sum()) * 100

            st.markdown("---")
            st.subheader("Prediction Result")
            st.success(f"**Best-Fit Job Category:** {predicted_role}")

            st.subheader("Top-3 Closest Role Matches")
            chart_df = pd.DataFrame({
                "Job Category": top3_roles,
                "Relative Confidence (%)": np.round(rel_probs, 2)
            }).set_index("Job Category")
            st.bar_chart(chart_df)

            with st.expander("View Extracted & Cleaned Resume Text"):
                st.write(cleaned)

# ==========================================
# MODE 2: ATS SCORE & JD MATCHER
# ==========================================
elif app_mode == "2. ATS Score & JD Matcher":
    st.title("ATS Score & Job Description Matcher")
    st.write("Compare your resume directly against a target Job Description to get your ATS Match Score and missing skill suggestions.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Step 1: Your Resume")
        resume_text = get_resume_input("mode2")

    with col2:
        st.subheader("Step 2: Target Job Description (JD)")
        jd_text = st.text_area(
            "Paste the Job Description here", height=280, key="jd_input"
        )

    if st.button("Check ATS Score", type="primary"):
        if not resume_text.strip() or not jd_text.strip():
            st.warning("Please provide both your Resume and the Job Description.")
        else:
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
                # Weighted ATS Score: 70% Skill Match + 30% Overall Text Similarity
                final_ats_score = round((0.7 * skill_score) + (0.3 * text_sim), 2)
            else:
                final_ats_score = round(text_sim, 2)

            st.markdown("---")
            st.subheader("ATS Analysis Report")

            # Score Display & Progress Bar
            st.metric(label="Overall ATS Match Score", value=f"{final_ats_score}%")
            st.progress(min(int(final_ats_score), 100))

            if final_ats_score >= 75:
                st.success("Strong Match! Your resume aligns well with this Job Description.")
            elif final_ats_score >= 50:
                st.info("Moderate Match. Adding the missing skills below will significantly boost your score.")
            else:
                st.error("Low Match. Consider tailoring your resume with key skills from the JD.")

            # Matched vs Missing Skills
            sk_col1, sk_col2 = st.columns(2)
            with sk_col1:
                st.markdown("#### Matched Skills")
                if matched_skills:
                    st.write(", ".join([f"`{s.upper()}`" for s in matched_skills]))
                else:
                    st.write("No direct technical skill overlap detected.")

            with sk_col2:
                st.markdown("#### Missing Skills (Suggested to Add)")
                if missing_skills:
                    st.write(", ".join([f"`{s.upper()}`" for s in missing_skills]))
                else:
                    st.success("Great! No major JD skills are missing from your resume.")
