import streamlit as st
import joblib
import re
import html
import numpy as np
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
CUSTOM_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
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
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E2E8F0 !important;
}
[data-testid="stSidebar"] * {
    color: #1E293B !important;
}
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] span {
    color: #0F172A;
}
[data-testid="stTabs"] button p {
    color: #475569 !important;
    font-weight: 600 !important;
}
[data-testid="stTabs"] button[aria-selected="true"] p {
    color: #0D9488 !important;
    font-weight: 700 !important;
}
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
div.stButton > button[kind="primary"] * {
    color: #FFFFFF !important;
}
textarea, [data-testid="stFileUploaderDropzone"] {
    background
