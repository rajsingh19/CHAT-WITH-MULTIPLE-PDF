import os
import pickle
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

INDEX_DIR = Path("faiss_index")
INDEX_FILE = INDEX_DIR / "index.faiss"
CHUNKS_FILE = INDEX_DIR / "chunks.pkl"
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"


# Load environment variables
load_dotenv()

# -------------------- Function 1 --------------------
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            if page.extract_text():
                text += page.extract_text()
    return text        

# -------------------- Function 2 --------------------
def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=10000,
        chunk_overlap=1000
    )
    chunks = text_splitter.split_text(text)
    return chunks

# -------------------- Function 3 --------------------
def get_vector_store(text_chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vectors = embeddings.embed_documents(
        text_chunks,
        task_type="retrieval_document"
    )
    if not vectors:
        raise ValueError("No embeddings were generated from the PDF text.")

    matrix = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(matrix)

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    with open(CHUNKS_FILE, "wb") as file:
        pickle.dump(text_chunks, file)


def load_vector_store():
    if not INDEX_FILE.exists() or not CHUNKS_FILE.exists():
        raise FileNotFoundError("Processed PDF index not found.")

    index = faiss.read_index(str(INDEX_FILE))
    with open(CHUNKS_FILE, "rb") as file:
        text_chunks = pickle.load(file)

    return index, text_chunks


def get_relevant_chunks(user_question, index, text_chunks, embeddings, top_k=4):
    question_vector = np.asarray(
        [embeddings.embed_query(user_question, task_type="retrieval_query")],
        dtype="float32"
    )
    faiss.normalize_L2(question_vector)

    top_k = min(top_k, len(text_chunks))
    _, indices = index.search(question_vector, top_k)

    return [text_chunks[i] for i in indices[0] if i != -1]

# -------------------- Function 4 --------------------
def get_conversational_chain():
    return ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        temperature=0.3
    )


def build_prompt(context, question):
    return f"""
    Answer the question as detailed as possible from the provided context.
    Make sure to provide all details.
    If the answer is not in the provided context, just say:
    "answer is not available in the context".

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

# -------------------- Function 5 --------------------
def user_input(user_question):
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
        index, text_chunks = load_vector_store()
        docs = get_relevant_chunks(user_question, index, text_chunks, embeddings)
        context = "\n\n".join(docs)

        model = get_conversational_chain()
        prompt = build_prompt(context, user_question)
        response = model.invoke([HumanMessage(content=prompt)])

        st.write("**Reply:**")
        st.write(response.content)
    except FileNotFoundError:
        st.error("❌ Please upload and process PDF files first!")
    except Exception as e:
        st.error(f"❌ An error occurred: {str(e)}")

# -------------------- Main Function --------------------
def main():
    st.set_page_config(page_title="Chat PDF")
    st.header("Chat with PDF using Gemini 💁")

    # Initialize session state
    if "pdf_processed" not in st.session_state:
        st.session_state.pdf_processed = False

    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question:
        if st.session_state.pdf_processed:
            user_input(user_question)
        else:
            st.warning("⚠️ Please upload and process PDF files first before asking questions.")

    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader(
            "Upload your PDF Files and Click on Submit & Process",
            accept_multiple_files=True
        )

        if st.button("Submit & Process"):
            if pdf_docs:
                with st.spinner("Processing..."):
                    try:
                        raw_text = get_pdf_text(pdf_docs)
                        if raw_text.strip():
                            text_chunks = get_text_chunks(raw_text)
                            get_vector_store(text_chunks)
                            st.session_state.pdf_processed = True
                            st.success("✅ PDFs processed successfully!")
                        else:
                            st.error("❌ No text found in PDF files. Please upload valid PDFs.")
                    except Exception as e:
                        st.error(f"❌ Error processing PDFs: {str(e)}")
            else:
                st.warning("Please upload at least one PDF file.")

# -------------------- Run App --------------------
if __name__ == "__main__":
    main()
