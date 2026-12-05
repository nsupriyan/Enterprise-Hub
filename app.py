
import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

from rag_pipeline import (
    process_pdf,
    ask_question,
    get_vectorstore
)

load_dotenv()

# -------------------- PAGE CONFIG --------------------

st.set_page_config(
    page_title="Enterprise Knowledge Hub",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- LIGHT PURPLE THEME --------------------

st.markdown("""
<style>

:root {
    --bg: #f4f6fc;
    --panel: #ffffff;
    --primary: #5b5bd6;
    --text: #20243a;
    --muted: #64748b;
}

.stApp {
    background: #f4f6fc;
    color: #20243a;
}

header[data-testid="stHeader"] {
    background: #f4f6fc;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* ---------------- SIDEBAR ---------------- */

[data-testid="stSidebar"] {
    background: #20243a !important;
    border-right: 1px solid #303955;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.sidebar-brand {
    font-size: 25px;
    font-weight: 800;
    color: #a5b4fc !important;
}

.sidebar-caption {
    color: #cbd5e1 !important;
}

/* SIDEBAR HEADINGS */

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #a5b4fc !important;
}

/* UPLOAD DOCUMENT AREA */

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #ffffff !important;
    border: 2px dashed #818cf8 !important;
    border-radius: 13px !important;
    padding: 12px !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] * {
    color: #20243a !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #6366f1 !important;
    color: #ffffff !important;
    border: none !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] button * {
    color: #ffffff !important;
}

/* SIDEBAR METRICS */

[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #c7d2fe !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

[data-testid="stSidebar"] [data-testid="stMetricLabel"],
[data-testid="stSidebar"] [data-testid="stMetricLabel"] * {
    color: #5b5bd6 !important;
}

[data-testid="stSidebar"] [data-testid="stMetricValue"],
[data-testid="stSidebar"] [data-testid="stMetricValue"] * {
    color: #20243a !important;
}

/* SIDEBAR ALERTS */

[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: #ffffff !important;
    border-radius: 10px !important;
}

[data-testid="stSidebar"] [data-testid="stAlert"] p {
    color: #20243a !important;
}

/* SIDEBAR BUTTONS */

[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg,#6366f1,#8b5cf6) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
}

[data-testid="stSidebar"] .stButton > button p {
    color: #ffffff !important;
}

/* SIDEBAR CAPTIONS */

[data-testid="stSidebar"] .stCaption {
    color: #cbd5e1 !important;
}

/* ---------------- MAIN TITLE ---------------- */

.main-title {
    font-size: 37px;
    font-weight: 850;
    color: #3730a3 !important;
}

.subtitle {
    color: #64748b !important;
    font-size: 15px;
    margin-top: 8px;
}

/* ---------------- HEADINGS ---------------- */

h1, h2, h3, h4 {
    color: #3730a3 !important;
}

.stMarkdown p,
.stMarkdown li {
    color: #20243a;
}

/* ---------------- METRIC CARDS ---------------- */

.metric-card {
    background: #ffffff;
    border: 1px solid #e0e7ff;
    border-radius: 17px;
    padding: 23px;
    min-height: 155px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.06);
    transition: 0.2s ease;
}

.metric-card:hover {
    border-color: #818cf8;
    transform: translateY(-3px);
}

.metric-label {
    color: #5b5bd6 !important;
    font-size: 14px;
    font-weight: 700;
}

.metric-value {
    color: #20243a !important;
    font-size: 34px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-description {
    color: #64748b !important;
    font-size: 12px;
    margin-top: 5px;
}

/* ---------------- BUTTONS ---------------- */

.stButton > button {
    background: linear-gradient(135deg,#6366f1,#8b5cf6) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    min-height: 48px;
    transition: 0.2s ease;
}

.stButton > button p {
    color: #ffffff !important;
}

.stButton > button:hover {
    background: #4338ca !important;
    transform: translateY(-2px);
}

/* ---------------- CHAT MESSAGES ---------------- */

[data-testid="stChatMessage"] {
    background: #ffffff !important;
    border: 1px solid #e0e7ff !important;
    border-radius: 15px;
    padding: 17px;
    margin-bottom: 14px;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #20243a !important;
    font-size: 15px;
    line-height: 1.7;
}

/* ---------------- CHAT INPUT ---------------- */

[data-testid="stChatInput"] {
    background: #ffffff !important;
    border: 2px solid #818cf8 !important;
    border-radius: 14px !important;
}

[data-testid="stChatInput"] textarea {
    color: #20243a !important;
    background: #ffffff !important;
    caret-color: #5b5bd6 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
}

/* ---------------- FILE UPLOADER MAIN ---------------- */

[data-testid="stFileUploader"] {
    background: #ffffff;
    border: 1px dashed #818cf8;
    border-radius: 13px;
    padding: 12px;
}

[data-testid="stFileUploader"] * {
    color: #20243a;
}

/* ---------------- EXPANDER ---------------- */

[data-testid="stExpander"] {
    background: #ffffff;
    border: 1px solid #c7d2fe;
    border-radius: 12px;
}

[data-testid="stExpander"] summary {
    color: #3730a3 !important;
}

/* ---------------- INPUTS ---------------- */

.stTextInput input,
.stTextArea textarea {
    background: #ffffff !important;
    color: #20243a !important;
    border: 1px solid #818cf8 !important;
}

/* ---------------- METRICS ---------------- */

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e0e7ff;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stMetricLabel"] {
    color: #5b5bd6 !important;
}

[data-testid="stMetricValue"] {
    color: #20243a !important;
}

/* ---------------- DIVIDERS ---------------- */

hr {
    border-color: #e0e7ff !important;
}

/* ---------------- ALERTS ---------------- */

[data-testid="stAlert"] {
    border-radius: 11px;
}

/* ---------------- FOOTER ---------------- */

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# -------------------- SESSION STATE --------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "questions_asked" not in st.session_state:
    st.session_state.questions_asked = 0

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


# -------------------- HELPER FUNCTIONS --------------------

def display_sources(sources):

    if not sources:
        return

    with st.expander("📚 View Document Sources"):

        for source in sources:

            if isinstance(source, dict):

                source_name = source.get("source", "Unknown")
                page_number = source.get("page", "Unknown")

                if isinstance(page_number, int):
                    page_number += 1

                st.markdown(
                    f"📄 **{source_name}** — Page {page_number}"
                )

            else:
                st.write(f"📄 {source}")


def metric_card(label, value, description):

    html = f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-description">{description}</div>
    </div>
    """

    st.markdown(html, unsafe_allow_html=True)


# -------------------- DATABASE STATUS --------------------

try:
    vectorstore = get_vectorstore()
    total_chunks = vectorstore._collection.count()
    database_connected = True

except Exception:
    total_chunks = 0
    database_connected = False


# -------------------- SIDEBAR --------------------

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">📚 Enterprise Hub</div>
        <div class="sidebar-caption">
            AI-Powered Knowledge Management
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📄 Upload Documents")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload your enterprise PDF document."
    )

    if uploaded_file is not None:

        st.caption(f"Selected file: {uploaded_file.name}")

        if st.button(
            "🚀 Process Document",
            use_container_width=True
        ):

            temp_path = None

            try:

                with st.spinner("Processing PDF document..."):

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as temp_file:

                        temp_file.write(uploaded_file.getvalue())
                        temp_path = temp_file.name

                    chunk_count, message = process_pdf(
                        temp_path,
                        uploaded_file.name
                    )

                st.success(message)
                st.info(f"Indexed chunks: {chunk_count}")
                st.rerun()

            except Exception as e:
                st.error(f"Processing error: {e}")

            finally:

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

    st.divider()

    st.markdown("### 🗄️ Database Status")

    st.metric("Indexed Chunks", total_chunks)

    if database_connected and total_chunks > 0:
        st.success("● ChromaDB Connected")

    elif database_connected:
        st.warning("No documents indexed")

    else:
        st.error("Database connection failed")

    st.divider()

    st.markdown("### ⚙️ Technology Stack")

    st.markdown("""
    🧠 Gemini AI

    🔎 Hybrid Search

    📊 BM25 + RRF

    🎯 Cross-Encoder

    🗄️ ChromaDB

    🐍 Python + Streamlit
    """)

    st.divider()

    st.markdown("### 💬 Chat Controls")

    if st.button(
        "🗑️ Clear Chat History",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.questions_asked = 0
        st.session_state.pending_question = None
        st.rerun()

    st.write("")
    st.caption("Enterprise Knowledge Hub | Premium AI Assistant")


# -------------------- MAIN HEADER --------------------

st.markdown(
    """
    <div class="main-title">
        📚 Enterprise Knowledge Hub
    </div>
    <div class="subtitle">
        Intelligent document search and AI-powered knowledge assistant
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")


# -------------------- DASHBOARD --------------------

col1, col2, col3 = st.columns(3)

with col1:
    metric_card(
        "📄 INDEXED CHUNKS",
        total_chunks,
        "Documents stored in ChromaDB"
    )

with col2:
    metric_card(
        "💬 QUESTIONS ASKED",
        st.session_state.questions_asked,
        "Total AI conversations"
    )

with col3:
    metric_card(
        "🧠 AI ENGINE",
        "Gemini",
        "Powered by Google AI"
    )

st.write("")
st.divider()


# -------------------- WELCOME SECTION --------------------

if not st.session_state.messages:

    st.markdown("## 👋 Welcome to Enterprise Knowledge Hub")

    st.markdown(
        "Your intelligent enterprise document assistant. "
        "Upload PDF documents and ask questions to retrieve "
        "information using advanced RAG."
    )

    st.write("")

    st.markdown("### ✨ Platform Features")

    feature_col1, feature_col2 = st.columns(2)

    with feature_col1:
        st.markdown("📄 PDF Document Processing")
        st.markdown("🔎 Semantic Vector Search")
        st.markdown("📊 BM25 Keyword Retrieval")
        st.markdown("🔗 Reciprocal Rank Fusion")

    with feature_col2:
        st.markdown("🎯 Cross-Encoder Reranking")
        st.markdown("🧠 Gemini AI Responses")
        st.markdown("🗄️ ChromaDB Storage")
        st.markdown("📚 Document Source References")

    st.divider()

    st.markdown("### 💡 Try Asking")

    suggestions = [
        "How many projects are listed in the document?",
        "What is the role of LangGraph?",
        "What are the mandatory project submission requirements?"
    ]

    suggestion_cols = st.columns(3)

    for i, suggestion in enumerate(suggestions):

        with suggestion_cols[i]:

            if st.button(suggestion, use_container_width=True):
                st.session_state.pending_question = suggestion
                st.rerun()


# -------------------- CHAT HISTORY --------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        display_sources(message.get("sources", []))


# -------------------- QUESTION INPUT --------------------

question = st.chat_input(
    "Ask anything about your uploaded documents..."
)

if st.session_state.pending_question:

    question = st.session_state.pending_question
    st.session_state.pending_question = None


# -------------------- GENERATE AI RESPONSE --------------------

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    st.session_state.questions_asked += 1

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("🔎 Searching documents and generating answer..."):

            try:

                answer, sources = ask_question(question)

                st.markdown(answer)

                display_sources(sources)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:

                error_message = f"Error generating answer: {e}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
