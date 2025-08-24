# app.py
import os
import re
import tempfile
import gc
from datetime import datetime
from functools import lru_cache

import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
import google.generativeai as genai

# ---------------------------
# CONFIG
# ---------------------------
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
GEN_MODEL = "models/gemini-1.5-flash"

# ---------------------------
# Session-state init with memory optimization
# ---------------------------
def init_session_state():
    default_state = {
        "chat_history": [],
        "conversation_memory": [],
        "document_summaries": {},
        "processed_docs": [],
        "chunks": [],
        "combined_text": ""
    }
    
    for key, value in default_state.items():
        if key not in st.session_state:
            st.session_state[key] = value

# ---------------------------
# Utilities with memory optimization
# ---------------------------
def simple_text_split(text: str, chunk_size: int = 1000, overlap: int = 200):
    if not text:
        return []
    chunks, start, text_len = [], 0, len(text)
    while start < text_len:
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start = max(0, end - overlap)
        if end >= text_len:
            break
    return chunks

def tokenize_to_set(s: str):
    if not s:
        return set()
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return {tok for tok in s.split() if len(tok) > 2}

# ---------------------------
# PDF extraction with memory cleanup
# ---------------------------
def extract_text_from_pdf_file(uploaded_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name
    
    try:
        reader = PdfReader(tmp_path)
        full_text = []
        for page in reader.pages:
            try:
                p_text = page.extract_text() or ""
            except Exception:
                p_text = ""
            if p_text:
                full_text.append(p_text)
        return "\n".join(full_text)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        # Force garbage collection
        gc.collect()

# ---------------------------
# Summarization with caching
# ---------------------------
@lru_cache(maxsize=16)
def generate_summary_excerpt(text_preview: str, doc_name: str) -> str:
    cleaned = " ".join((text_preview or "").split())
    truncated = cleaned[:2000]
    prompt = f"""
Summarize the following document excerpt in 2–3 concise paragraphs.

Excerpt:
{truncated}
"""
    try:
        model = genai.GenerativeModel(GEN_MODEL)
        resp = model.generate_content(prompt)
        return (resp.text or "").strip()
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg and "quota" in error_msg.lower():
            return f"Summary generation error: Daily query limit exceeded for {doc_name}. Please try again tomorrow."
        return f"Summary generation error for {doc_name}: {error_msg}"

# ---------------------------
# Chunk retrieval with efficiency improvements
# ---------------------------
def get_relevant_chunks(question: str, chunks: list, top_k: int = 3):
    q_tokens = tokenize_to_set(question)
    if not q_tokens or not chunks:
        return [], 0.0, 0

    scores = []
    overlap_counts = []
    for c in chunks:
        c_tokens = tokenize_to_set(c["text"])
        overlap = len(q_tokens & c_tokens)
        overlap_counts.append(overlap)
        score = overlap / max(1, len(q_tokens))
        scores.append(score)

    paired_sorted = sorted(zip(chunks, scores, overlap_counts), key=lambda x: x[1], reverse=True)
    top = [p[0] for p in paired_sorted[:top_k]]
    best_score = paired_sorted[0][1] if paired_sorted else 0.0
    max_overlap_tokens = paired_sorted[0][2] if paired_sorted else 0
    return top, best_score, max_overlap_tokens

# ---------------------------
# Gemini answer builders with improved error handling
# ---------------------------
def answer_using_pdf_context(context_chunks: list, question: str):
    context_text = "\n\n".join([c["text"] for c in context_chunks if c.get("text")])
    prompt = f"""
You are an AI assistant that MUST answer strictly from the provided PDF context.

PDF Context:
{context_text}

Question:
{question}

Instructions:
- Use ONLY the PDF context above.
- Provide a structured, detailed answer with examples (if any).
- If the exact answer is not present, say so (do NOT use outside knowledge).
"""
    try:
        model = genai.GenerativeModel(GEN_MODEL)
        resp = model.generate_content(prompt)
        return (resp.text or "").strip()
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg and "quota" in error_msg.lower():
            return "I'm unable to process your request at the moment because the daily query limit has been exceeded. Please try again tomorrow."
        return f"Error generating PDF-based answer: {error_msg}"

def answer_using_gemini_knowledge(question: str):
    # More explicit prompt to ensure the required phrase is included
    prompt = f"""
You are an AI assistant. The user has asked a question that is not covered in the uploaded PDF.

Follow these instructions EXACTLY:
1. Begin your response with: "This question is not relevant to the uploaded PDF."
2. Then provide a helpful answer to the question using your general knowledge.
3. Make your answer detailed and include examples where appropriate.

Question: {question}

Your response must start with "This question is not relevant to the uploaded PDF.":
"""
    try:
        model = genai.GenerativeModel(GEN_MODEL)
        resp = model.generate_content(prompt, generation_config={
            "temperature": 0.2, 
            "max_output_tokens": 800,
            "top_p": 0.95
        })
        response_text = (resp.text or "").strip()
        
        # Ensure the response starts with the required phrase
        if not response_text.startswith("This question is not relevant to the uploaded PDF."):
            response_text = "This question is not relevant to the uploaded PDF. " + response_text
            
        return response_text
    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg and "quota" in error_msg.lower():
            return "I'm unable to process your request at the moment because the daily query limit has been exceeded. Please try again tomorrow."
        return f"Error generating general answer: {error_msg}"

# ---------------------------
# Memory management
# ---------------------------
def push_to_memory(question: str, answer: str):
    st.session_state.conversation_memory.append(
        {"timestamp": datetime.now().isoformat(timespec="seconds"), "question": question, "answer": answer}
    )
    # Keep only the last 20 conversations to manage memory
    if len(st.session_state.conversation_memory) > 20:
        st.session_state.conversation_memory = st.session_state.conversation_memory[-20:]

def display_chat_history():
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.markdown(f"**🧑 You:** {msg['content']}")
        else:
            st.markdown(f"**🤖 Assistant:** {msg['content']}")

# ---------------------------
# Clear chat function
# ---------------------------
def clear_chat():
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    gc.collect()

# ---------------------------
# Streamlit UI
# ---------------------------
def main():
    st.set_page_config(
        page_title="PDF Chat", 
        layout="wide",
        page_icon="📚"
    )
    init_session_state()

    with st.sidebar:
        tab_up, tab_sum, tab_set = st.tabs(["📁 Upload", "📝 Summarize", "⚙️ Settings"])

        # UPLOAD tab
        with tab_up:
            st.header("Upload PDFs")
            uploaded = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
            if st.button("🔄 Process Documents", key="process_btn"):
                if not uploaded:
                    st.warning("Please upload at least one PDF.")
                else:
                    # Clear previous data to free memory
                    st.session_state.document_summaries.clear()
                    st.session_state.processed_docs.clear()
                    st.session_state.chunks.clear()
                    st.session_state.combined_text = ""
                    gc.collect()

                    with st.spinner("Processing documents..."):
                        progress_bar = st.progress(0)
                        for i, f in enumerate(uploaded):
                            try:
                                text = extract_text_from_pdf_file(f)
                            except Exception as e:
                                st.error(f"Failed to read {getattr(f, 'name', 'file')}: {str(e)}")
                                continue

                            if not text.strip():
                                st.warning(f"No text extracted from {getattr(f, 'name', 'file')}")
                                continue

                            fname = getattr(f, 'name', 'uploaded_pdf')
                            st.session_state.processed_docs.append(fname)
                            st.session_state.combined_text += "\n" + text

                            try:
                                summ = generate_summary_excerpt(text[:2000], fname)
                            except Exception:
                                summ = "Summary generation failed."
                            st.session_state.document_summaries[fname] = summ

                            local_chunks = simple_text_split(text, chunk_size=1000, overlap=200)
                            for ch in local_chunks:
                                st.session_state.chunks.append({"text": ch, "source": fname})
                            
                            progress_bar.progress((i + 1) / len(uploaded))

                        if st.session_state.chunks:
                            st.success(f"Processed {len(uploaded)} documents. You can now ask questions.")
                        else:
                            st.warning("No text extracted from uploaded PDFs.")

        # SUMMARIZE tab
        with tab_sum:
            st.header("Summaries")
            if st.session_state.document_summaries:
                for name, summ in st.session_state.document_summaries.items():
                    with st.expander(f"{name}", expanded=False):
                        st.write(summ)
            else:
                st.info("No summaries yet — upload and process PDFs first.")

        # SETTINGS tab
        with tab_set:
            st.header("Settings")
            if st.button("🧹 Clear Chat", key="clear_chat_btn"):
                clear_chat()
                st.success("Chat history cleared.")

    # Main chat area
    st.header("💬 Chat with your PDFs")
    st.write("Ask questions about uploaded PDFs.")

    try:
        user_q = st.chat_input("Type your question here…")
    except Exception:
        user_q = st.text_input("Type your question here…")

    if user_q:
        if not st.session_state.chunks:
            st.warning("Please upload and process PDFs first before asking questions.")
        else:
            top_chunks, best_score, max_overlap = get_relevant_chunks(user_q, st.session_state.chunks, top_k=3)
            RELEVANCE_THRESHOLD = 0.35
            MIN_OVERLAP_TOKENS = 2

            if best_score >= RELEVANCE_THRESHOLD and max_overlap >= MIN_OVERLAP_TOKENS:
                with st.spinner("Answering using PDF context..."):
                    answer = answer_using_pdf_context(top_chunks, user_q)
            else:
                with st.spinner("Answering from general knowledge..."):
                    answer = answer_using_gemini_knowledge(user_q)

            st.session_state.chat_history.append({"role": "user", "content": user_q})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            push_to_memory(user_q, answer)

    if st.session_state.chat_history:
        st.write("---")
        display_chat_history()

if __name__ == "__main__":
    main()