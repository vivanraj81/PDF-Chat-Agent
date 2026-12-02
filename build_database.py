# ============================================================
# WEEK 2 - SCRIPT 1: Build the vector database from a PDF
# CLI version of the indexing pipeline. RAG - INDEXING half.
# PDF -> Extract -> Chunk -> Embed -> ChromaDB (persisted)
# Run: python build_database.py --pdf sample.pdf --db chroma_db
# ============================================================

import os
import argparse
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DEFAULT_PDF = "sample.pdf"
DEFAULT_DB_DIR = "chroma_db"
EMBED_MODEL = "models/gemini-embedding-001"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def build_db(pdf_path: str, db_dir: str) -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not set. Create .env file. See .env.example")

    if not os.path.exists(pdf_path):
        print(f"ERROR: {pdf_path} not found.")
        print(f"Put a text-based PDF at {pdf_path} or pass --pdf <path>")
        raise SystemExit(1)

    print(f"Loading {pdf_path} ...")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    print(f"Loaded {len(pages)} pages.")

    if not pages or all(not p.page_content.strip() for p in pages):
        print("ERROR: No extractable text. Is this a scanned image PDF? Try OCR.")
        raise SystemExit(1)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)
    print(f"Split into {len(chunks)} chunks.")
    print("-" * 60)
    print("Example chunk (first 300 chars):")
    print(chunks[0].page_content[:300])
    print("-" * 60)

    print("Embedding chunks and building DB (calls Gemini API)...")
    embedder = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embedder,
        persist_directory=db_dir,
    )

    print(f"Database built and saved to ./{db_dir} [{len(chunks)} vectors]")
    print("Next: python ask_pdf.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ChromaDB from a PDF")
    parser.add_argument("--pdf", default=DEFAULT_PDF, help="Path to PDF file")
    parser.add_argument("--db", default=DEFAULT_DB_DIR, help="ChromaDB dir")
    args = parser.parse_args()
    build_db(args.pdf, args.db)


if __name__ == "__main__":
    main()
