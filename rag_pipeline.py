
import os
import re
import hashlib

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


# -------------------- ENVIRONMENT --------------------

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chroma_db")

COLLECTION_NAME = "company_knowledge"

EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash-lite"

RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker = None


# -------------------- API KEY --------------------

def check_api_key():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY missing. Check your .env file."
        )

    return api_key


# -------------------- EMBEDDINGS --------------------

def get_embeddings():

    check_api_key()

    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL
    )


# -------------------- VECTOR STORE --------------------

def get_vectorstore():

    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=DB_PATH
    )

    return vectorstore


# -------------------- TOKENIZATION --------------------

def tokenize_text(text):

    return re.findall(r"\b\w+\b", text.lower())


# -------------------- DOCUMENT KEY --------------------

def get_document_key(document):

    source = document.metadata.get("source", "unknown")
    page = document.metadata.get("page", 0)

    content_hash = hashlib.md5(
        document.page_content.encode("utf-8")
    ).hexdigest()

    return f"{source}_{page}_{content_hash}"


# -------------------- CROSS ENCODER --------------------

def get_reranker():

    global _reranker

    if _reranker is None:

        print("Loading Cross-Encoder model...")

        _reranker = CrossEncoder(
            RERANKER_MODEL_NAME,
            device="cpu",
            max_length=512
        )

        print("Cross-Encoder model loaded successfully.")

    return _reranker


# -------------------- RERANK DOCUMENTS --------------------

def rerank_documents(
    question,
    documents,
    top_k=4
):

    if not documents:
        return []

    try:

        reranker = get_reranker()

        pairs = [
            [question, document.page_content]
            for document in documents
        ]

        scores = reranker.predict(pairs)

        scored_documents = list(zip(documents, scores))

        scored_documents.sort(
            key=lambda item: item[1],
            reverse=True
        )

        final_documents = []

        print("\n========== CROSS-ENCODER RERANKING ==========")

        for rank, (document, score) in enumerate(
            scored_documents[:top_k],
            start=1
        ):

            print(f"\nRank: {rank}")
            print(f"Relevance Score: {score:.4f}")
            print("Source:", document.metadata.get("source"))
            print("Page:", document.metadata.get("page"))

            final_documents.append(document)

        print("\n=============================================\n")

        return final_documents

    except Exception as e:

        print("Cross-Encoder error:", e)

        return documents[:top_k]


# -------------------- HYBRID SEARCH --------------------

def hybrid_search(
    question,
    vectorstore,
    top_k=3
):

    stored_data = vectorstore.get(
        include=["documents", "metadatas"]
    )

    all_documents = []

    for content, metadata in zip(
        stored_data["documents"],
        stored_data["metadatas"]
    ):

        all_documents.append(
            Document(
                page_content=content,
                metadata=metadata or {}
            )
        )

    if not all_documents:
        return []

    # VECTOR SEARCH

    vector_results = vectorstore.similarity_search(
        question,
        k=min(8, len(all_documents))
    )

    # BM25 SEARCH

    tokenized_corpus = [
        tokenize_text(doc.page_content)
        for doc in all_documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_question = tokenize_text(question)

    bm25_scores = bm25.get_scores(tokenized_question)

    bm25_indexes = sorted(
        range(len(bm25_scores)),
        key=lambda index: bm25_scores[index],
        reverse=True
    )[:8]

    bm25_results = [
        all_documents[index]
        for index in bm25_indexes
    ]

    # RECIPROCAL RANK FUSION

    rrf_scores = {}
    document_lookup = {}

    def add_ranked_results(results, weight=1.0):

        for rank, document in enumerate(results, start=1):

            key = get_document_key(document)

            document_lookup[key] = document

            rrf_scores[key] = (
                rrf_scores.get(key, 0)
                + weight / (60 + rank)
            )

    add_ranked_results(vector_results)
    add_ranked_results(bm25_results)

    sorted_keys = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )

    rrf_candidates = [
        document_lookup[key]
        for key in sorted_keys[:8]
    ]

    # CROSS ENCODER RERANKING

    final_results = rerank_documents(
        question,
        rrf_candidates,
        top_k=top_k
    )

    print("\n========== ADVANCED HYBRID RAG ==========")
    print("QUESTION:", question)
    print("VECTOR RESULTS:", len(vector_results))
    print("BM25 RESULTS:", len(bm25_results))
    print("RRF CANDIDATES:", len(rrf_candidates))
    print("FINAL RERANKED RESULTS:", len(final_results))
    print("=========================================\n")

    return final_results


# -------------------- PDF PROCESSING --------------------

def process_pdf(
    pdf_path,
    original_filename=None
):

    try:

        vectorstore = get_vectorstore()

        loader = PyPDFLoader(pdf_path)

        documents = loader.load()

        documents = [
            doc for doc in documents
            if doc.page_content.strip()
        ]

        if not documents:
            return 0, "No readable text found in PDF."

        filename = (
            original_filename
            if original_filename
            else os.path.basename(pdf_path)
        )

        # PDF HASH

        with open(pdf_path, "rb") as file:

            pdf_hash = hashlib.sha256(
                file.read()
            ).hexdigest()

        # DUPLICATE DETECTION

        existing_data = vectorstore.get(
            where={"file_hash": pdf_hash},
            include=["metadatas"]
        )

        if existing_data["ids"]:

            return 0, f"{filename} is already indexed."

        # METADATA

        for document in documents:

            document.metadata["source"] = filename
            document.metadata["file_hash"] = pdf_hash

        # TEXT SPLITTING

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            return 0, "No text chunks generated."

        # DOCUMENT IDS

        ids = []

        for index, chunk in enumerate(chunks):

            chunk_hash = hashlib.sha256(
                chunk.page_content.encode("utf-8")
            ).hexdigest()

            chunk_id = hashlib.md5(
                f"{pdf_hash}_{index}_{chunk_hash}".encode()
            ).hexdigest()

            ids.append(chunk_id)

        # ADD TO CHROMA

        vectorstore.add_documents(
            documents=chunks,
            ids=ids
        )

        return len(chunks), f"Successfully indexed {filename}."

    except Exception as e:

        return 0, f"PDF processing failed: {e}"


# -------------------- RESPONSE TEXT EXTRACTION --------------------

def extract_response_text(response):

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

            elif isinstance(item, str):

                text_parts.append(item)

        return "\n".join(text_parts)

    return str(content)


# -------------------- INFORMATION UNAVAILABLE --------------------

def is_information_unavailable(answer):

    fallback_phrases = [
        "This information is not available in the uploaded documents.",
        "The information is not available in the uploaded documents."
    ]

    return any(
        phrase.lower() in answer.lower()
        for phrase in fallback_phrases
    )


# -------------------- ASK QUESTION --------------------

def ask_question(question):

    try:

        check_api_key()

        vectorstore = get_vectorstore()

        # HYBRID SEARCH - TOP K 4

        relevant_docs = hybrid_search(
            question,
            vectorstore,
            top_k=4
        )

        if not relevant_docs:

            return (
                "This information is not available in the uploaded documents.",
                []
            )

        # BUILD CONTEXT

        context_parts = []

        for document in relevant_docs:

            source = document.metadata.get(
                "source",
                "Unknown"
            )

            page = document.metadata.get(
                "page",
                "Unknown"
            )

            if isinstance(page, int):
                page += 1

            context_parts.append(
                f"""
Source: {source}
Page: {page}

Content:
{document.page_content}
"""
            )

        context = "\n\n".join(context_parts)

        print("\n========== CONTEXT SENT TO GEMINI ==========")
        print(context)
        print("============================================\n")

        # IMPROVED PROMPT

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """
You are an Enterprise Knowledge Assistant.

Answer the user's question using the supplied document context.

Important instructions:
1. Read the complete context carefully.
2. Find the relevant information in the context.
3. Answer directly when the information is present.
4. You may combine related information from the context.
5. Do not use outside knowledge.
6. Do not invent facts.
7. If the answer is genuinely absent from the context,
   respond exactly:

This information is not available in the uploaded documents.

Keep the answer clear and concise.
"""
            ),
            (
                "human",
                """
DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

Give the answer based only on the document context.
"""
            )
        ])

        # GEMINI MODEL

        llm = ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            temperature=0
        )

        chain = prompt | llm

        response = chain.invoke({
            "context": context,
            "question": question
        })

        # RAW GEMINI RESPONSE DEBUGGING

        print("\n========== RAW GEMINI RESPONSE ==========")
        print(response.content)
        print("=========================================\n")

        answer = extract_response_text(
            response
        ).strip()

        # SOURCE INFORMATION

        sources = []

        seen_sources = set()

        for document in relevant_docs:

            source_name = document.metadata.get(
                "source",
                "Unknown"
            )

            page_number = document.metadata.get(
                "page",
                "Unknown"
            )

            source_key = (
                source_name,
                page_number
            )

            if source_key not in seen_sources:

                seen_sources.add(source_key)

                sources.append({
                    "source": source_name,
                    "page": page_number
                })

        # FALLBACK CHECK

        if is_information_unavailable(answer):

            return (
                "This information is not available in the uploaded documents.",
                []
            )

        return answer, sources

    except Exception as e:

        print("RAG ERROR:", e)

        return (
            f"An error occurred: {e}",
            []
        )
