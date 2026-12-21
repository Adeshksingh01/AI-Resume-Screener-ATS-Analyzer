# 📄 AI Resume Screener & ATS Analyzer

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Linear%20SVM-F7931E?logo=scikit-learn)](https://scikit-learn.org/)
[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen)](https://ai-resume-screener-ats-analyzer.streamlit.app/)

An end-to-end NLP and Machine Learning web application that automates resume screening and simulates a real-world **Applicant Tracking System (ATS)**. Built with **Scikit-Learn** and deployed on **Streamlit Community Cloud**, it predicts best-fit job categories across 25 roles and evaluates resumes against target Job Descriptions (JDs) with actionable skill gap analysis.

🔗 **Live App:** [Launch AI Resume Screener & ATS Analyzer](https://ai-resume-screener-ats-analyzer.streamlit.app/)

---

## ✨ Key Features

### 1. 🎯 Job Role Predictor (Mode 1)
- **Dual Input Support:** Upload `.pdf` or `.txt` resumes (automatic text extraction via `PyPDF2`) or paste raw resume text directly.
- **Automated NLP Cleaning:** Strips URLs, emails, special characters, and noise before vectorization.
- **Best-Fit Prediction:** Classifies resumes into **25 industry job categories** using a Tuned Linear SVM.
- **Top-3 Role Confidence Chart:** Visualizes the top 3 closest matching roles using scaled SVM decision margins to highlight borderline or multi-disciplinary profiles.

### 2. 📊 ATS Score & JD Matcher (Mode 2)
- **Weighted ATS Match Score:** Computes a realistic match percentage combining:
  - **70% Skill Match** (overlap against extracted JD skills)
  - **30% Context Similarity** (TF-IDF Cosine Similarity between full resume and JD)
- **Skill Gap Analysis:** Automatically extracts and displays **Matched Skills** alongside **Missing / Recommended Skills** to help candidates tailor their resumes.

---

## 🧠 Model Architecture & Performance

The classification pipeline uses a **TF-IDF Vectorizer** paired with a hyperparameter-tuned **Linear Support Vector Machine (`LinearSVC`)**.

| Metric / Parameter | Value |
| :--- | :--- |
| **Algorithm** | Tuned Linear SVM (`C=1.0`, `class_weight='balanced'`, `loss='squared_hinge'`) |
| **Test Accuracy** | **91.18%** |
| **Weighted F1-Score** | **88.94%** |
| **Macro F1-Score** | **0.87** |
| **Target Classes** | 25 Job Categories |
| **Serialization** | `joblib` (compressed `.pkl` artifacts) |

---

## 🛠️ Tech Stack

- **Frontend & Deployment:** Streamlit, Streamlit Community Cloud
- **Machine Learning & NLP:** Scikit-Learn, TF-IDF, Cosine Similarity, Regex
- **Data Handling & Utilities:** Pandas, NumPy, Joblib, PyPDF2

---

## 📁 Project Structure

```text
AI-Resume-Screener-ATS-Analyzer/
├── Ai_Resume_Screener_ATS_Analyzer_Model.ipynb # ML model for live prediction
├── app.py                                      # Multi-mode Streamlit web application
├── tuned_linear_svm_resume_classifier.pkl      # Trained & tuned Linear SVM model
├── tfidf_vectorizer.pkl                        # Fitted TF-IDF vectorizer
├── label_encoder.pkl                           # Target job category encoder
├── requirements.txt                            # Python dependencies
└── README.md                                   # Project documentation
