# ============================================================
# generator.py — Generate discharge summary using HuggingFace model
# ============================================================

from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline


def generate_discharge_summary(case_description, retriever):
    """Generate a realistic discharge summary using FAISS retriever + Flan-T5 model."""
    print("🧠 Retrieving similar cases...")
    
    # ✅ Retrieve relevant hospital cases
    docs = retriever.similarity_search(case_description, k=3)
    context = "\n\n".join([d.page_content for d in docs])

    # ✅ Initialize Hugging Face summarization model
    summarizer = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        tokenizer="google/flan-t5-base",
        max_length=512
    )

    # Wrap in LangChain-compatible pipeline
    llm = HuggingFacePipeline(pipeline=summarizer)

    # ✅ Well-structured summarization prompt
    prompt = (
        f"Using the following hospital records:\n\n{context}\n\n"
        f"Write a clear, concise, and professional discharge summary for the patient case:\n"
        f"{case_description}\n\n"
        "The summary should include diagnosis, treatment, discharge condition, and insurance details "
        "based on similar cases. Write it in natural medical language."
    )

    # ✅ Correct invocation (previously llm(prompt))
    result = llm.invoke(prompt)

    # HuggingFacePipeline returns a LangChain Output object
    if isinstance(result, dict) and "text" in result:
        return result["text"]
    elif isinstance(result, str):
        return result
    elif isinstance(result, list) and "generated_text" in result[0]:
        return result[0]["generated_text"]
    else:
        return str(result)
