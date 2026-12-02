"""
Understand EMBEDDINGS with a fun experiment.
Converts text to vectors and shows semantic search by cosine similarity.
Run: python embeddings_playground.py
"""

import math
import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

EMBED_MODEL = "models/gemini-embedding-001"


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity 0..1 - higher = more similar meaning."""
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


def main() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY missing. Check .env.example")

    embedder = GoogleGenerativeAIEmbeddings(model=EMBED_MODEL)

    sentences = [
        "The cat sat on the mat",
        "A kitten is resting on the rug",
        "The stock market dropped today",
    ]
    question = "Where is the cat?"

    print("Converting text to vectors (calling the embedding API)...")
    sentence_vectors = embedder.embed_documents(sentences)
    question_vector = embedder.embed_query(question)

    print(f"Each text became a vector of {len(question_vector)} dimensions.")
    print(f"First 5 numbers of question vector: {question_vector[:5]}\n")

    print(f"❓ Question: \"{question}\"\n")
    print("Similarity scores (higher = more relevant):")

    scores = []
    for sentence, vector in zip(sentences, sentence_vectors):
        score = cosine_similarity(question_vector, vector)
        scores.append((score, sentence))
        print(f"  {score:.4f}  ←  \"{sentence}\"")

    best_score, best_sentence = max(scores)
    print(f"\n🏆 Most relevant: \"{best_sentence}\" (score {best_score:.4f})")
    print("\n💡 'kitten resting on rug' scores HIGH even though it shares")
    print("   almost no words with 'Where is the cat?'. That's semantic search!")


if __name__ == "__main__":
    main()
