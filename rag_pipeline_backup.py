
import os
import hashlib

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate


# ==================================================
# 1. ENVIRONMENT CONFIGURATION
# ==================================================

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(BASE_DIR, "chroma_db")

COLLECTION_NAME = "company_knowledge"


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
# 5. FILE HASH GENERATION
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

        # Generate unique PDF hash
        file_hash = calculate_file_hash(file_path)

        # Check duplicate PDF
        existing = vectorstore.get(
            where={"file_hash": file_hash}
        )

        if existing and existing.get("ids"):

            return (
                0,
                f"'{original_filename}' is already uploaded and indexed."
            )

        # Load PDF
        loader = PyPDFLoader(file_path)

        documents = loader.load()

        # Remove empty pages
        documents = [
            doc for doc in documents
            if doc.page_content.strip()
        ]

        if not documents:

            return 0, "No readable text found in this PDF."

        # Split text into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", " ", ""]
        )

        chunks = text_splitter.split_documents(
            documents
        )

        if not chunks:

            return 0, "No text chunks could be created."

        # Add metadata
        for chunk in chunks:

            chunk.metadata["source"] = original_filename

            chunk.metadata["file_hash"] = file_hash

        # Generate unique chunk IDs
        ids = []

        for index, chunk in enumerate(chunks):

            chunk_id = hashlib.sha256(
                f"{file_hash}_{index}".encode()
            ).hexdigest()

            ids.append(chunk_id)

        # Store chunks in ChromaDB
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
# 7. GEMINI RESPONSE TEXT EXTRACTION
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
# 8. CHECK UNAVAILABLE ANSWER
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
# 9. ASK QUESTION - RAG PIPELINE
# ==================================================

def ask_question(question):

    try:

        # Initialize vector database
        vectorstore = get_vectorstore()

        # Retrieve relevant document chunks
        results = vectorstore.similarity_search_with_score(
            question,
            k=4
        )

        if not results:

            return (
                "This information is not available in the uploaded documents.",
                []
            )

        # Prepare context
        context_parts = []

        sources = []

        for document, score in results:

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
                    page_number = int(page_number) + 1

                    source_text = (
                        f"{source_name} (Page {page_number})"
                    )

                except (ValueError, TypeError):

                    source_text = source_name

            else:

                source_text = source_name

            if source_text not in sources:

                sources.append(source_text)

        context = "\n\n".join(context_parts)

        # Debug information
        print("\n========== RAG RETRIEVAL ==========")

        print("QUESTION:", question)

        for index, (document, score) in enumerate(results):

            print(f"\nDOCUMENT {index + 1}")

            print("SOURCE:", document.metadata.get("source"))

            print("DISTANCE:", score)

            print("CONTENT:", document.page_content[:300])

        print("\n===================================")

        # Prompt template
        prompt = ChatPromptTemplate.from_template(
            """
You are an Enterprise Knowledge Assistant.

Answer the user's question using ONLY the information
provided in the context below.

STRICT RULES:

1. Do not use outside knowledge.
2. Do not invent facts or information.
3. If the answer is not present in the context,
   respond with exactly:

   This information is not available in the uploaded documents.

4. Give clear and structured answers.
5. Use bullet points when appropriate.
6. Answer only what the context supports.

CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""
        )

        # Initialize Gemini LLM
        llm = ChatGoogleGenerativeAI(
            model="gemini-3.5-flash-lite"
        )

        # Generate answer
        chain = prompt | llm

        response = chain.invoke({
            "context": context,
            "question": question
        })

        answer = extract_response_text(
            response.content
        )

        if not answer:

            return (
                "This information is not available in the uploaded documents.",
                []
            )

        # Hide sources if information is unavailable
        if is_information_unavailable(answer):

            return answer, []

        # Return answer with relevant sources
        return answer, sources

    except Exception as error:

        print("RAG ERROR:", error)

        return (
            f"Error: {error}",
            []
        )

