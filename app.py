
import os
from datetime import datetime

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_classic.prompts import PromptTemplate


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()


def load_css():
    with open("style.css", "r", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


# ==========================================
# PDF PROCESSING
# ==========================================

def get_pdf_text(pdf_docs):
    text = ""

    for pdf in pdf_docs:
        pdf.seek(0)
        pdf_reader = PdfReader(pdf)

        for page in pdf_reader.pages:
            text += (page.extract_text() or "") + "\n"

    return text


def get_text_chunks(text, model_name):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(text)
    return chunks


def get_vector_store(text_chunks, model_name, api_key):

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vector_store = FAISS.from_texts(
        text_chunks,
        embedding=embeddings
    )

    vector_store.save_local("faiss_index")

    return vector_store


# ==========================================
# CONVERSATIONAL CHAIN
# ==========================================

def get_conversational_chain(model_name, vector_store=None, api_key=None):

    prompt_template = """
You are a helpful research paper assistant.

Answer the user's question using the provided PDF context.

Instructions:
1. Carefully examine all the provided context before answering.
2. Identify research paper titles, project titles, objectives,
   authors, methodologies, findings, and conclusions when requested.
3. If the question asks for a title, look for title-like headings
   in the context.
4. Give clear and accurate answers.
5. Do not invent information or make assumptions.
6. If the requested information is genuinely absent from the
   provided context, say:
   "This information is not available in the uploaded document."

Context:
{context}

Question:
{question}

Answer:
"""

    model = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.3,
        google_api_key=api_key
    )

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    chain = load_qa_chain(
        model,
        chain_type="stuff",
        prompt=prompt
    )

    return chain


# ==========================================
# USER INPUT / RAG FUNCTION
# ==========================================

def user_input(
    user_question,
    model_name,
    api_key,
    pdf_docs,
    conversation_history
):

    if not api_key:
        st.error("Gemini API key is missing.")
        return

    if not pdf_docs:
        st.warning("Please upload and process a PDF first.")
        return

    try:

        with st.spinner("Searching your documents..."):

            text = get_pdf_text(pdf_docs)

            if not text.strip():
                st.error("Could not extract text from the uploaded PDF.")
                return

            text_chunks = get_text_chunks(text, model_name)

            if not text_chunks:
                st.error("No text chunks could be created.")
                return

            vector_store = get_vector_store(
                text_chunks,
                model_name,
                api_key
            )

            docs = vector_store.similarity_search(
                user_question,
                k=5
            )

            chain = get_conversational_chain(
                model_name,
                vector_store=vector_store,
                api_key=api_key
            )

            response = chain(
                {
                    "input_documents": docs,
                    "question": user_question
                },
                return_only_outputs=True
            )

            response_output = response["output_text"]

            pdf_names = [pdf.name for pdf in pdf_docs]

            conversation_history.append(
                (
                    user_question,
                    response_output,
                    model_name,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    ", ".join(pdf_names)
                )
            )

    except Exception as e:

        print("RAG Application Error:", repr(e))

        st.error(
            "Unable to generate an answer. "
            "Please check your internet connection and Gemini API access."
        )


# ==========================================
# MAIN APPLICATION
# ==========================================

def main():

    st.set_page_config(
        page_title="Paper Assistant",
        page_icon="📚",
        layout="wide"
    )

    load_css()

    # Initialize session state

    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []

    if "uploaded_docs" not in st.session_state:
        st.session_state.uploaded_docs = None

    # Gemini configuration

    model_name = "Google AI"
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        st.error("Gemini API key is not configured.")
        st.stop()

    # ======================================
    # HEADER
    # ======================================

    header_left, header_right = st.columns([4, 1])

    with header_left:

        st.markdown(
            """
            <div class="app-header">
                <span class="header-icon">◫</span>
                <span>Paper Assistant</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    with header_right:

        st.markdown(
            """
            <div class="header-badge">
                AI Document Assistant
            </div>
            """,
            unsafe_allow_html=True
        )

    # ======================================
    # SIDEBAR
    # ======================================

    with st.sidebar:

        st.markdown(
            '<h2 class="sidebar-heading">Menu</h2>',
            unsafe_allow_html=True
        )

        # Rerun and Reset buttons

        col1, col2 = st.columns(2)

        with col1:

            if st.button("↻  Rerun", use_container_width=True):
                st.rerun()

        with col2:

            if st.button("♧  Reset", use_container_width=True):

                st.session_state.conversation_history = []
                st.session_state.uploaded_docs = None

                st.rerun()

        st.markdown(
            '<div class="sidebar-divider"></div>',
            unsafe_allow_html=True
        )

        # Upload PDF

        st.markdown(
            '<h3 class="upload-heading">Upload PDF</h3>',
            unsafe_allow_html=True
        )

        pdf_docs = st.file_uploader(
            "Upload your PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="pdf_uploader"
        )

        if pdf_docs:

            st.markdown(
                f"""
                <div class="file-info">
                    📄 {len(pdf_docs)} PDF file(s) selected
                </div>
                """,
                unsafe_allow_html=True
            )

        # Submit button

        if st.button(
            "Submit & Process",
            use_container_width=True,
            type="primary"
        ):

            if pdf_docs:

                st.session_state.uploaded_docs = pdf_docs

                st.success("PDF files are ready!")

            else:

                st.warning("Please upload PDF files first.")

        st.markdown(
            '<div class="sidebar-divider"></div>',
            unsafe_allow_html=True
        )

        # Download conversation history

        if st.session_state.conversation_history:

            df = pd.DataFrame(
                st.session_state.conversation_history,
                columns=[
                    "Question",
                    "Answer",
                    "Model",
                    "Timestamp",
                    "PDF Name"
                ]
            )

            csv_data = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="↓  Download conversation history",
                data=csv_data,
                file_name="conversation_history.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:

            st.markdown(
                '<p class="download-text">Download conversation history</p>',
                unsafe_allow_html=True
            )

    # ======================================
    # MAIN CHAT AREA
    # ======================================

    
    if not st.session_state.conversation_history:

           st.markdown(
             """<div class="welcome-section">
                <div class="welcome-icon">✧</div>
                <h1>PaperLens</h1>
                <p>Your intelligent research paper companion.</p>
                </div>""",
              unsafe_allow_html=True
            )


    # Display conversation history

    for question, answer, model, timestamp, pdf_name in (
        st.session_state.conversation_history
    ):

        with st.chat_message("user", avatar="👤"):

            st.markdown(question)

        with st.chat_message("assistant", avatar="✨"):

            st.markdown(answer)

    # ======================================
    # CHAT INPUT
    # ======================================

    user_question = st.chat_input(
        "Ask something about your PDFs..."
    )

    if user_question:

        selected_docs = (
            st.session_state.uploaded_docs
            if st.session_state.uploaded_docs
            else pdf_docs
        )

        user_input(
            user_question,
            model_name,
            api_key,
            selected_docs,
            st.session_state.conversation_history
        )

        st.rerun()

if __name__ == "__main__":
    main()
