
import os

import faiss
import numpy as np

from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile"
)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

TOP_K = int(os.getenv("TOP_K", "5"))

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Check your .env file."
    )


client = Groq(api_key=GROQ_API_KEY)


# =====================================================
# 2. LOAD EMBEDDING MODEL
# =====================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Embedding model loaded successfully!")


# =====================================================
# 3. PDF EXTRACTION
# =====================================================

def extract_pdf(pdf_path):

    reader = PdfReader(pdf_path)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            documents.append({
                "text": text.strip(),
                "page": page_number
            })

    return documents


# =====================================================
# 4. TEXT CHUNKING
# =====================================================

def chunk_text(documents):

    chunks = []

    for document in documents:

        words = document["text"].split()

        start = 0

        while start < len(words):

            end = start + CHUNK_SIZE

            chunk = " ".join(words[start:end])

            if chunk.strip():

                chunks.append({
                    "text": chunk,
                    "page": document["page"]
                })

            start += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# =====================================================
# 5. CREATE VECTOR DATABASE
# =====================================================

def create_vector_database(chunks):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# =====================================================
# 6. RETRIEVE RELEVANT DOCUMENTS
# =====================================================

def retrieve_context(question, index, chunks):

    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype="float32"
    )

    k = min(TOP_K, len(chunks))

    scores, indices = index.search(
        question_embedding,
        k
    )

    retrieved_chunks = []

    for score, idx in zip(scores[0], indices[0]):

        if idx != -1:

            retrieved_chunks.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": float(score)
            })

    return retrieved_chunks


# =====================================================
# 7. PROMPT GENERATION
# =====================================================

def create_prompt(question, context, mode):

    instructions = {

        "1": """
        Answer the question using the study material.

        Explain the answer clearly with relevant examples.
        """,

        "2": """
        Explain the requested topic in beginner-friendly language.

        Follow this structure:

        1. Definition
        2. Detailed explanation
        3. How it works
        4. Real-world example
        5. Advantages and disadvantages if relevant
        6. Important points to remember
        """,

        "3": """
        Create a detailed and well-organized summary.

        Include:
        - Main concepts
        - Important definitions
        - Key points
        - Important examples
        """,

        "4": """
        Generate 10 multiple-choice questions.

        Every question must contain:
        - Four options
        - Correct answer
        - Explanation of the answer
        """,

        "5": """
        Prepare examination questions from the study material.

        Include:
        - 5 short-answer questions
        - 5 long-answer questions
        - Important topics to revise
        """
    }

    prompt = f"""
You are an intelligent AI Study Assistant.

You help students understand their study materials.

RULES:

1. Use the provided PDF context as your primary source.
2. Do not invent information or claim unsupported facts
   are present in the PDF.
3. If the requested information is not available in the
   retrieved context, clearly say so.
4. Explain technical concepts in simple language.
5. Give practical examples whenever useful.
6. Mention the relevant PDF page numbers.

STUDY MATERIAL CONTEXT:

{context}

STUDENT REQUEST:

{question}

TASK:

{instructions[mode]}

Generate a clear and educational response.
"""

    return prompt


# =====================================================
# 8. GROQ LLM RESPONSE
# =====================================================

def generate_answer(question, retrieved_chunks, mode):

    context = ""

    for chunk in retrieved_chunks:

        context += f"""
        [PDF Page: {chunk['page']}]

        {chunk['text']}

        """

    prompt = create_prompt(
        question,
        context,
        mode
    )

    response = client.chat.completions.create(
        model=GROQ_MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.3,

        max_tokens=3000
    )

    return response.choices[0].message.content


# =====================================================
# 9. DISPLAY SOURCES
# =====================================================

def display_sources(retrieved_chunks):

    print("\n" + "=" * 60)
    print("RETRIEVED PDF SOURCES")
    print("=" * 60)

    pages = sorted({
        chunk["page"]
        for chunk in retrieved_chunks
    })

    print("Relevant pages:", pages)

    print("=" * 60)


# =====================================================
# 10. MAIN TERMINAL APPLICATION
# =====================================================

def main():

    print("\n" + "=" * 60)
    print("       AI PDF STUDY ASSISTANT")
    print("             LLM + RAG")
    print("=" * 60)

    pdf_path = input(
        "\nEnter your PDF file path: "
    ).strip().strip('"')

    if not os.path.isfile(pdf_path):
        print("\nPDF file not found!")
        return

    if not pdf_path.lower().endswith(".pdf"):
        print("\nPlease provide a PDF file!")
        return

    print("\nExtracting PDF content...")

    documents = extract_pdf(pdf_path)

    if not documents:
        print("\nNo readable text found in the PDF.")
        print("Scanned PDFs require OCR.")
        return

    print(
        f"Successfully extracted {len(documents)} pages."
    )

    print("\nCreating text chunks...")

    chunks = chunk_text(documents)

    print(f"Created {len(chunks)} chunks.")

    print("\nCreating FAISS vector database...")

    index = create_vector_database(chunks)

    print("\n" + "=" * 60)
    print("       PDF READY FOR LEARNING!")
    print("=" * 60)

    while True:

        print("\nSELECT YOUR LEARNING MODE")

        print("\n1. Ask a Question")
        print("2. Explain a Topic")
        print("3. Summarize Study Material")
        print("4. Generate MCQs")
        print("5. Exam Preparation")
        print("6. Exit")

        mode = input(
            "\nEnter your choice: "
        ).strip()

        if mode == "6":

            print("\nThank you for using AI Study Assistant!")
            break

        if mode not in ["1", "2", "3", "4", "5"]:

            print("\nInvalid choice. Try again.")
            continue

        question = input(
            "\nEnter your question or topic: "
        ).strip()

        if not question:
            print("\nPlease enter a question or topic.")
            continue

        print("\nSearching relevant PDF content...")

        retrieved_chunks = retrieve_context(
            question,
            index,
            chunks
        )

        print("\nGenerating AI response...\n")

        answer = generate_answer(
            question,
            retrieved_chunks,
            mode
        )

        print("\n" + "=" * 60)
        print("AI STUDY ASSISTANT RESPONSE")
        print("=" * 60)

        print(answer)

        display_sources(retrieved_chunks)


if __name__ == "__main__":

    main()
