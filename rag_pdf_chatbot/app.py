import streamlit as st
import tempfile
import os

from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

st.set_page_config(page_title="RAG PDF Q&A", page_icon="📄")
st.title("📄 Interactive PDF Chatbot (RAG)")

# ---------------- Sidebar ----------------
st.sidebar.header("Configuration")
api_key = st.sidebar.text_input("Groq API Key", type="password")
uploaded_file = st.sidebar.file_uploader("Upload your PDF", type=["pdf"])

st.sidebar.markdown(
    "Get a free Groq API key at "
    "[console.groq.com/keys](https://console.groq.com/keys)"
)

# ---------------- Session state ----------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None

# ---------------- Build the RAG chain when a new file is uploaded ----------------
if uploaded_file and api_key:
    # Only reprocess if it's a new file
    if st.session_state.processed_file != uploaded_file.name:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        with st.spinner("Processing PDF and generating embeddings..."):
            # Load
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()

            # Split
            splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
            chunks = splitter.split_documents(docs)

            # Embed
            embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            vector_store = FAISS.from_documents(chunks, embedding)

            # Retriever
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})

            # LLM
            model = ChatOpenAI(
                model="openai/gpt-oss-120b",
                temperature=0,
                base_url="https://api.groq.com/openai/v1",
                api_key=api_key,
            )

            # Prompt
            template = """
You are a helpful assistant. Answer the user's question using ONLY the following context.
If the answer isn't in the context, say you don't know.

Context: {context}
Question: {question}
"""
            prompt = ChatPromptTemplate.from_template(template)

            def format_docs(retrieved_docs):
                return "\n\n".join(d.page_content for d in retrieved_docs)

            # RAG chain
            rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | model
                | StrOutputParser()
            )

            st.session_state.rag_chain = rag_chain
            st.session_state.processed_file = uploaded_file.name
            st.session_state.messages = []  # reset chat on new doc

        os.unlink(tmp_path)
        st.success(f"'{uploaded_file.name}' processed successfully! Ask a question below.")

elif not uploaded_file:
    st.info("👈 Upload a PDF in the sidebar to get started.")
elif not api_key:
    st.warning("👈 Enter your Groq API key in the sidebar to get started.")

# ---------------- Chat interface ----------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask a question about your PDF..."):
    if st.session_state.rag_chain is None:
        st.error("Please upload a PDF and enter your API key first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = st.session_state.rag_chain.invoke(question)
                st.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
