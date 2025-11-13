# ============================================================
# retriever.py — Build FAISS retriever for patient dataset
# ============================================================

import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter


def load_and_prepare_data(file_path):
    """Load hospital dataset and create readable text for each record."""
    print("📦 Loading dataset...")
    df = pd.read_csv(file_path, dtype=str, low_memory=False)
    df.fillna("Unknown", inplace=True)

    # ✅ Convert each row into a readable summary for RAG retrieval
    df["record_text"] = df.apply(lambda x:
        f"A {x.get('Gender','Unknown')} patient aged {x.get('Age Group','Unknown')} "
        f"was admitted to {x.get('Facility Name','Unknown')} hospital in {x.get('Hospital County','Unknown')}, "
        f"{x.get('Hospital Service Area','Unknown')}. The primary diagnosis was "
        f"{x.get('CCSR Diagnosis Description','Unknown')} and the main procedure performed was "
        f"{x.get('CCSR Procedure Description','Unknown')}. The patient was admitted via "
        f"{x.get('Type of Admission','Unknown')} route, stayed for {x.get('Length of Stay','Unknown')} days, "
        f"and was discharged to {x.get('Patient Disposition','Unknown')}. The treatment cost was "
        f"{x.get('Total Costs','Unknown')} USD, and insurance was covered under "
        f"{x.get('Payment Typology 1','Unknown')}.", axis=1)
    
    return df


def create_vector_store(df):
    """Create FAISS index for semantic retrieval (limited rows for memory safety)."""
    print("⚙️ Creating FAISS retriever...")

    # Limit rows to avoid memory overflow (adjust as needed)
    start_row, end_row = 30901, 32000
    df = df.iloc[start_row:end_row].reset_index(drop=True)
    print(f"📊 Using rows {start_row}–{end_row} ({len(df)} total)")

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-MiniLM-L3-v2")
    text_splitter = CharacterTextSplitter(chunk_size=512, chunk_overlap=50)

    # Split text into chunks
    all_texts = []
    for text in df["record_text"].tolist():
        all_texts.extend(text_splitter.split_text(text))

    print(f"📦 Creating FAISS index for {len(all_texts)} text chunks...")
    db = FAISS.from_texts(all_texts, embedding=embeddings)

    print("✅ FAISS vector store ready.")
    return db
