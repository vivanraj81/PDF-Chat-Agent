# ============================================================
# WEEK 2 - SCRIPT 2: Chat with your PDF (terminal version)
# RAG - ANSWERING half: question -> embed -> top-k retrieve -> LLM answer
# Run: python ask_pdf.py (after build_database.py)
# ============================================================

import os
import argparse
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_chroma import Chroma

load_dotenv()

DEFAULT_DB_DIR = "chroma_db"
EMBED_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"
RETRIEVER_K = 4

PROMPT_TEMPLATE = """You are a helpful assistant answering questions about a document.
Use ONLY the context below to answer. If the answer is not in the context,
say: "I could not find this in the document."

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""


def load_db(db_dir: str):
    if not os.path.exists(db_dir):
        print(f"ERROR: no database found at {db_dir}. Run first: python build_database.py")
        raise SystemExit(1)

    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not set. Check .env")

    embedder = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)
    db = Chroma(persist_directory=db_dir, embedding_function=embedder)
    retriever = db.as_retriever(search_kwargs={"k": RETRIEVER_K})
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.2)
    return retriever, llm


def answer_question(retriever, llm, question: str) -> tuple[str, list]:
    docs = retriever.invoke(question)
    context = "\n\n---\n\n".join(d.page_content for d in docs)
    prompt = PROMPT_TEMPLATE.format(context=context, question=question)
    response = llm.invoke(prompt)
    pages_used = sorted({d.metadata.get("page", "?") for d in docs})
    return response.content, pages_used


def main():
    parser = argparse.ArgumentParser(description="Chat with your PDF via ChromaDB")
    parser.add_argument("--db", default=DEFAULT_DB_DIR, help="ChromaDB directory")
    args = parser.parse_args()

    retriever, llm = load_db(args.db)

    print("=" * 60)
    print("PDF Chat Agent (terminal). Type 'quit' to exit.")
    print("=" * 60)

    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("Bye! DB saved - run again anytime.")
            break
        if not question:
            continue

        try:
            answer, pages = answer_question(retriever, llm, question)
            print("\nANSWER:")
            print(answer)
            print(f"\n(Sources: PDF pages {pages})")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
