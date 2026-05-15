import os
import streamlit as st
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_openai import ChatOpenAI

from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# =========================
# LOAD ENV VARIABLES
# =========================

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

# =========================
# STREAMLIT PAGE
# =========================

st.set_page_config(
    page_title="College FAQ Chatbot",
    page_icon="🎓"
)

st.title("🎓 AI College FAQ Chatbot")

# =========================
# LOAD TEXT FILE
# =========================

loader = TextLoader(
    "college_faq_dataset.txt",
    encoding="utf-8"
)

documents = loader.load()

# =========================
# SPLIT DOCUMENTS
# =========================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

docs = text_splitter.split_documents(documents)

# =========================
# EMBEDDINGS
# =========================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# =========================
# CREATE / LOAD FAISS
# =========================

if os.path.exists("faiss_db"):

    vectorstore = FAISS.load_local(
        "faiss_db",
        embeddings,
        allow_dangerous_deserialization=True
    )

else:

    vectorstore = FAISS.from_documents(
        docs,
        embeddings
    )

    vectorstore.save_local("faiss_db")

# =========================
# OPENROUTER MODEL
# =========================

llm = ChatOpenAI(
    model=MODEL_NAME,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    temperature=0.3
)

# =========================
# PROMPT TEMPLATE
# =========================

prompt = ChatPromptTemplate.from_template(
    """
Answer the question using only the provided context.

Context:
{context}

Question:
{input}
"""
)

# =========================
# QA CHAIN
# =========================

chain = create_stuff_documents_chain(
    llm,
    prompt
)

# =========================
# CHAT HISTORY
# =========================

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display old messages
for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# =========================
# USER INPUT
# =========================

query = st.chat_input("Ask a question about the college")

if query:

    # Save user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": query
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    # Similarity search
    docs_result = vectorstore.similarity_search(
        query,
        k=3
    )

    # Generate answer
    response = chain.invoke(
        {
            "context": docs_result,
            "input": query
        }
    )

    answer = response

    # Save AI response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    with st.chat_message("assistant"):
        st.markdown(answer)