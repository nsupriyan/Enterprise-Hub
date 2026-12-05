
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


# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(BASE_DIR, "chroma_db")

COLLECTION_NAME = "company_knowledge"

UNAVAILABLE_MESSAGE = (
    "This information is not available in the uploaded documents."
)


# ==================================================
# 2. API KEY VALIDATION
# ==================================================

def check_api_key():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY not found. Check your .env file."
        )

    return api_key


# ==================================================
# 3. GEMINI EMBEDDINGS
# ==================================================

def get_embeddings():

    check_api_key()

    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001"
    )


# ==================================================
# 4. CHROMADB VECTOR STORE
# ==================================================

def get_vectorstore():

    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=DB_PATH
    )

    return vectorstore


# ==================================================
# 5. FILE HASH
# ==================================================

def calculate_file_hash(file_path):

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for block in iter(
            lambda: file.read(4096),
            b""
        ):

            sha256.update(block)

    return sha256.hexdigest()


# ==================================================
# 6. PDF PROCESSING
# ==================================================

def process_pdf(file_path, original_filename):

    try:

        vectorstore = get_vectorstore()

        file_hash = calculate_file_hash(file_path)

        # Check whether the PDF is already indexed
        existing = vectorstore.get(
            where={"file_hash": file_hash}
        )

        if existing and existing.get("ids"):

            return (
                0,
                f"'{original_filename}' is already uploaded and indexed."
            )

        loader = PyPDFLoader(file_path)

        documents = loader.load()

        documents = [
            doc for doc in documents
            if doc.page_content.strip()
        ]

        if not documents:

            return 0, "No readable text found in this PDF."

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )

        chunks = text_splitter.split_documents(documents)

        if not chunks:

            return 0, "No text chunks could be created."

        ids = []

        for index, chunk in enumerate(chunks):

            chunk.metadata["source"] = original_filename
            chunk.metadata["file_hash"] = file_hash

            chunk_id = hashlib.sha256(
                f"{file_hash}_{index}".encode()
            ).hexdigest()

            ids.append(chunk_id)

        vectorstore.add_documents(
            documents=chunks,
            ids=ids
        )

        return (
            len(chunks),
            f"Successfully processed '{original_filename}'."
        )

    except Exception as error:

        return 0, f"PDF processing error: {error}"


# ==================================================
# 7. TEXT TOKENIZATION FOR BM25
# ==================================================

def tokenize_text(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# ==================================================
# 8. DOCUMENT IDENTIFIER
# ==================================================

def get_document_key(document):

    source = document.metadata.get("source", "")
    page = document.metadata.get("page", "")

    content_hash = hashlib.sha256(
        document.page_content.encode("utf-8")
    ).hexdigest()

    return f"{source}_{page}_{content_hash}"


# ==================================================
# 9. HYBRID SEARCH
# ==================================================

def hybrid_search(question, vectorstore, top_k=4):

    # Get all currently indexed documents from ChromaDB
    stored_data = vectorstore.get(
        include=["documents", "metadatas"]
    )

    stored_documents = stored_data.get("documents") or []
    stored_metadatas = stored_data.get("metadatas") or []

    if not stored_documents:

        return []

    # Reconstruct LangChain documents
    all_documents = []

    for content, metadata in zip(
        stored_documents,
        stored_metadatas
    ):

        all_documents.append(
            Document(
                page_content=content,
                metadata=metadata or {}
            )
        )

    # ----------------------------------------------
    # A. VECTOR SEARCH
    # ----------------------------------------------

    vector_results = vectorstore.similarity_search(
        question,
        k=min(8, len(all_documents))
    )

    # ----------------------------------------------
    # B. BM25 KEYWORD SEARCH
    # ----------------------------------------------

    tokenized_corpus = [
        tokenize_text(doc.page_content)
        for doc in all_documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    tokenized_question = tokenize_text(question)

    bm25_scores = bm25.get_scores(tokenized_question)

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda index: bm25_scores[index],
        reverse=True
    )[:min(8, len(all_documents))]

    keyword_results = [
        all_documents[index]
        for index in bm25_indices
    ]

    # ----------------------------------------------
    # C. RECIPROCAL RANK FUSION
    # ----------------------------------------------

    fused_scores = {}
    document_lookup = {}

    def add_ranked_results(documents, weight=1.0):

        for rank, document in enumerate(documents, start=1):

            key = get_document_key(document)

            document_lookup[key] = document

            rrf_score = weight / (60 + rank)

            fused_scores[key] = (
                fused_scores.get(key, 0) + rrf_score
            )

    add_ranked_results(vector_results)
    add_ranked_results(keyword_results)

    # ----------------------------------------------
    # D. RERANKING
    # ----------------------------------------------

    reranked_keys = sorted(
        fused_scores,
        key=lambda key: fused_scores[key],
        reverse=True
    )

    final_results = [
        document_lookup[key]
        for key in reranked_keys[:top_k]
    ]

    print("\n========== HYBRID RAG ==========")
    print("QUESTION:", question)
    print("VECTOR RESULTS:", len(vector_results))
    print("BM25 RESULTS:", len(keyword_results))
    print("RERANKED RESULTS:", len(final_results))

    for index, document in enumerate(final_results, start=1):

        print(f"\nRERANKED DOCUMENT {index}")
        print("SOURCE:", document.metadata.get("source"))
        print("PAGE:", document.metadata.get("page"))
        print("CONTENT:", document.page_content[:250])

    print("\n================================")

    return final_results


# ==================================================
# 10. GEMINI RESPONSE EXTRACTION
# ==================================================

def extract_response_text(content):

    if isinstance(content, str):

        return content.strip()

    if isinstance(content, list):

        text_parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":

                    text_parts.append(
                        block.get("text", "")
                    )

            elif isinstance(block, str):

                text_parts.append(block)

        return "\n".join(text_parts).strip()

    return str(content).strip()


# ==================================================
# 11. UNAVAILABLE ANSWER DETECTION
# ==================================================

def is_information_unavailable(answer):

    answer_lower = answer.lower()

    unavailable_phrases = [
        "not available in the uploaded documents",
        "not found in the provided context",
        "not mentioned in the uploaded documents",
        "information is not available",
        "cannot find this information in the documents"
    ]

    return any(
        phrase in answer_lower
        for phrase in unavailable_phrases
    )


# ==================================================
# 12. ASK QUESTION - ADVANCED RAG
# ==================================================

def ask_question(question):

    try:

        vectorstore = get_vectorstore()

        # Run Hybrid Search + Reranking
        retrieved_documents = hybrid_search(
            question=question,
            vectorstore=vectorstore,
            top_k=4
        )

        if not retrieved_documents:

            return UNAVAILABLE_MESSAGE, []

        # Build context and sources
        context_parts = []
        sources = []

        for document in retrieved_documents:

            context_parts.append(
                document.page_content
            )

            source_name = document.metadata.get(
                "source",
                "Unknown document"
            )

            page_number = document.metadata.get(
                "page",
                None
            )

            if page_number is not None:

                try:

                    source_text = (
                        f"{source_name} (Page {int(page_number) + 1})"
                    )

                except (ValueError, TypeError):

                    source_text = source_name

            else:

                source_text = source_name

            if source_text not in sources:

                sources.append(source_text)

        context = "\n\n".join(context_parts)

        # Strict document-grounded prompt
        prompt = ChatPromptTemplate.from_template(
            """
You are an Enterprise Knowledge Assistant.

Answer the user's question using ONLY the information
provided in the context below.

STRICT RULES:

1. Never use outside knowledge.
2. Never invent facts or information.
3. If the answer is not present in the context,
   respond with exactly:

   This information is not available in the uploaded documents.

4. Give clear and structured answers.
5. Use bullet points when appropriate.
6. Only provide information supported by the context.

CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""
        )

        # Gemini LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite"
        )

        chain = prompt | llm

        response = chain.invoke({
            "context": context,
            "question": question
        })

        answer = extract_response_text(
            response.content
        )

        if not answer:

            return UNAVAILABLE_MESSAGE, []

        # Hide irrelevant sources for fallback answers
        if is_information_unavailable(answer):

            return answer, []

        return answer, sources

    except Exception as error:

        print("ADVANCED RAG ERROR:", error)

        return f"Error: {error}", []


