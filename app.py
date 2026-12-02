# ============================================================
# PDF Chat Agent - Streamlit Web App (Interview-ready version)
# RAG: PyPDFLoader -> RecursiveSplitter -> Gemini Embeddings -> ChromaDB -> Gemini Chat
# Run: streamlit run app.py
# ============================================================

import os
import tempfile
from typing import List

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_core.documents import Document

# ---- Config --------------------------------------------------------
# Centralized constants - easy to tweak in interview discussion
CHAT_MODEL = "gemini-2.5-flash"
EMBED_MODEL = "models/gemini-embedding-001"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVER_K = 4
MAX_FILE_SIZE_MB = 20

PROMPT_TEMPLATE = """You are a helpful assistant answering questions about a document.
Use ONLY the context below to answer. If the answer is not in the context,
say: "I could not find this in the document."

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

# ---- API key: works BOTH locally (.env) and on Streamlit Cloud (secrets) ----
load_dotenv()

def get_api_key() -> str | None:
    """Resolve GOOGLE_API_KEY from env or Streamlit secrets."""
    key = os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    try:
        if "GOOGLE_API_KEY" in st.secrets:
            return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass
    return None


api_key = get_api_key()
if not api_key:
    st.set_page_config(page_title="PDF Chat Agent", page_icon="📄", layout="wide")
    st.error(
        "🚨 GOOGLE_API_KEY not found. Set it in `.env` locally or in Streamlit Cloud Secrets.\n\n"
        "Get a key at https://aistudio.google.com/app/apikey"
    )
    st.code("GOOGLE_API_KEY=your_key_here", language="bash")
    st.stop()
else:
    os.environ["GOOGLE_API_KEY"] = api_key

# ---- Page setup ----------------------------------------------------
st.set_page_config(page_title="PDF Chat Agent", page_icon="📄", layout="wide")
st.title("📄 PDF Chat Agent")
st.caption(
    "Upload a PDF and ask questions about it. Powered by RAG: "
    "LangChain + ChromaDB + Gemini. Built by Sarvesh Kommawar."
)

# ---- Session state: survives Streamlit reruns ----------------------
if "db" not in st.session_state:
    st.session_state.db = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None

def clear_session() -> None:
    st.session_state.db = None
    st.session_state.messages = []
    st.session_state.pdf_name = None

# ---- Sidebar: upload + indexing ------------------------------------
with st.sidebar:
    st.header("1. Upload your PDF")

    uploaded = st.file_uploader("Choose a PDF file", type="pdf")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", disabled=st.session_state.db is None):
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("🔄 Reset Doc", disabled=st.session_state.db is None):
            clear_session()
            st.rerun()

    if uploaded is not None and uploaded.name != st.session_state.pdf_name:
        # Validate file size (DoS protection)
        file_size_mb = uploaded.size / (1024 * 1024)
        if file_size_mb > MAX_FILE_SIZE_MB:
            st.error(f"File too large: {file_size_mb:.1f}MB > {MAX_FILE_SIZE_MB}MB limit")
            st.stop()

        with st.spinner("Reading, chunking and embedding your PDF..."):
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded.getvalue())
                    tmp_path = tmp.name

                pages = PyPDFLoader(tmp_path).load()

                if not pages or all(not p.page_content.strip() for p in pages):
                    st.error("No extractable text found. Is this a scanned PDF? Try OCR first.")
                    st.stop()

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
                )
                chunks: List[Document] = splitter.split_documents(pages)

                embedder = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
                st.session_state.db = Chroma.from_documents(chunks, embedder)
                st.session_state.pdf_name = uploaded.name
                st.session_state.messages = []

                st.success(f"Indexed {len(pages)} pages into {len(chunks)} chunks. Ask away!")

            except Exception as e:
                st.error(f"Failed to process PDF: {e}")
                st.stop()
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

    if st.session_state.pdf_name:
        st.info(f"Active document: {st.session_state.pdf_name}")

    st.divider()
    st.markdown(
        "**How it works**\n\n"
        "1. PDF is split into ~1000-char chunks\n"
        "2. Chunks become embedding vectors (ChromaDB)\n"
        "3. Your question retrieves the 4 most similar chunks\n"
        "4. Gemini answers ONLY from those chunks\n"
        "5. Source pages are cited - no hallucinations"
    )
    st.caption(f"Config: chunk={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}, k={RETRIEVER_K}")

# ---- Main area: the chat -------------------------------------------
if st.session_state.db is None:
    st.info("👈 Upload a PDF in the sidebar to start chatting.")
else:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask something about your PDF...")

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    retriever = st.session_state.db.as_retriever(
                        search_kwargs={"k": RETRIEVER_K}
                    )
                    docs = retriever.invoke(question)
                    context = "\n\n---\n\n".join(d.page_content for d in docs)
                    prompt = PROMPT_TEMPLATE.format(context=context, question=question)

                    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)
                    answer = llm.invoke(prompt).content

                    pages_used = sorted({d.metadata.get("page", "?") for d in docs})
                    full_reply = f"{answer}\n\n*Sources: PDF pages {pages_used}*"
                    st.markdown(full_reply)

                    with st.expander("Show retrieved chunks (the evidence)"):
                        for i, d in enumerate(docs, 1):
                            st.markdown(
                                f"**Chunk {i} (page {d.metadata.get('page', '?')}):**"
                            )
                            st.text(d.page_content[:600])

                except Exception as e:
                    error_msg = f"Error generating answer: {e}"
                    st.error(error_msg)
                    full_reply = error_msg

        st.session_state.messages.append(
            {"role": "assistant", "content": full_reply}
        )
