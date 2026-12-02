# ============================================================
# STEP 1: Prove your API key works and you can talk to Gemini.
# Run: python hello_gemini.py
# ============================================================

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

def main() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY missing. See .env.example")

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)

    question = "Explain RAG (Retrieval-Augmented Generation) in 3 simple sentences, like I am new to AI."

    print(f"Asking Gemini: {question}")
    print("-" * 60)

    response = llm.invoke(question)

    print(response.content)
    print("-" * 60)
    print("SUCCESS! Your API key works. You just made your first LLM call.")


if __name__ == "__main__":
    main()
