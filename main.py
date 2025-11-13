# ============================================================
# app.py — Streamlit UI for Discharge Summary Generator
# ============================================================

import streamlit as st
from generator import generate_discharge_summary
from retriever import load_and_prepare_data, create_vector_store
from datetime import datetime

# ------------------------------------------------------------
# Streamlit App Configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="Discharge Summary Generator",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
    <style>
    /* Clean, minimal styling */
    .main {
        padding-top: 3rem;
    }
    
    /* Simple header */
    h1 {
        font-size: 2.2rem !important;
        font-weight: 600 !important;
        color: #1a1a1a !important;
        margin-bottom: 0.5rem !important;
    }
    
    .subtitle {
        font-size: 1.05rem;
        color: #666;
        margin-bottom: 2.5rem;
        line-height: 1.6;
    }
    
    /* Text area improvements */
    .stTextArea textarea {
        font-size: 1rem !important;
        line-height: 1.6 !important;
    }
    
    /* Clean button */
    .stButton>button {
        background-color: #2563eb;
        color: white;
        border: none;
        padding: 0.6rem 2rem;
        font-size: 1rem;
        font-weight: 500;
        border-radius: 6px;
        margin-top: 1rem;
    }
    
    .stButton>button:hover {
        background-color: #1e40af;
    }
    
    /* Summary box */
    .summary-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1.5rem;
        margin-top: 1.5rem;
        font-size: 0.95rem;
        line-height: 1.7;
    }
    
    /* Status messages */
    div[data-testid="stAlert"] {
        border-radius: 6px;
    }
    
    /* Footer */
    .footer {
        margin-top: 4rem;
        padding-top: 2rem;
        border-top: 1px solid #e5e7eb;
        text-align: center;
        color: #6b7280;
        font-size: 0.9rem;
    }
    
    /* Remove extra spacing */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Info box */
    .info-box {
        background-color: #eff6ff;
        border-left: 3px solid #3b82f6;
        padding: 1rem;
        margin: 1.5rem 0;
        border-radius: 4px;
        font-size: 0.95rem;
        color: #1e40af;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.title("🏥 Discharge Summary Generator")
st.markdown('<p class="subtitle">Enter patient case details below. Our AI will analyze similar cases from the hospital database and generate a comprehensive discharge summary.</p>', unsafe_allow_html=True)

# ------------------------------------------------------------
# Load and Cache FAISS retriever
# ------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_retriever():
    df = load_and_prepare_data("dataset.csv")
    retriever = create_vector_store(df)
    return retriever

with st.spinner("Loading dataset and initializing retriever..."):
    retriever = load_retriever()

st.markdown('<div class="info-box">✓ System initialized and ready to generate summaries</div>', unsafe_allow_html=True)

# ------------------------------------------------------------
# User Input Section
# ------------------------------------------------------------
st.subheader("Case Information")

user_input = st.text_area(
    "Patient case description",
    placeholder="Example: 72-year-old male admitted with acute MI, underwent PCI with stent placement to LAD. Post-procedure course uncomplicated. Started on dual antiplatelet therapy. Discharged on hospital day 3 with cardiology follow-up.",
    height=140,
    help="Include admission reason, key diagnoses, treatments, and discharge plan"
)

# ------------------------------------------------------------
# Generate Summary Button
# ------------------------------------------------------------
if st.button("Generate Summary"):
    if not user_input.strip():
        st.warning("Please enter a case description first.")
    else:
        with st.spinner("Generating discharge summary..."):
            try:
                summary = generate_discharge_summary(user_input, retriever)
                
                st.success("Summary generated successfully")
                
                st.markdown("#### Discharge Summary")
                st.markdown(f'<div class="summary-box">{summary.replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)

                # Save log
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                with open("summary_log.txt", "a", encoding="utf-8") as log:
                    log.write(f"\n[{timestamp}]\nInput: {user_input}\n\nSummary:\n{summary}\n{'-'*80}\n")

                # Download button
                st.download_button(
                    label="Download Summary as TXT",
                    data=summary,
                    file_name=f"discharge_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain"
                )

            except Exception as e:
                st.error(f"Error generating summary: {str(e)}")

# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------
st.markdown("""
    <div class="footer">
        Built by Nirmal Chaturvedi • Powered by LangChain, Streamlit & HuggingFace
    </div>
""", unsafe_allow_html=True)