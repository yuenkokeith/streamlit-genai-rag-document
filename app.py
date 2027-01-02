import os

os.environ["NLTK_DATA"] = "/tmp/nltk_data"
os.environ["HF_HOME"] = "/tmp/huggingface"
os.environ["XDG_CACHE_HOME"] = "/tmp/.cache"

import streamlit as st

from rag_utility import process_document_to_chroma_db, answer_question

# streamlit page setup
st.set_page_config(
    page_title="🚀 Generative AI Document APP with RAG powered",
    page_icon="",
    layout="centered",
)

# set the working directory
working_dir = os.getcwd()

st.title("🚀 Generative AI Document APP with RAG powered")
st.write("Hello! This is Sin Yuen Ko, and a GenAI powered document system with RAG implemented")
st.write("This RAG-powered bot can allow loading custom/internal information to the LLM and hence upate, more precise and extend the LLM functionility")
st.write("🌌 Technology Stack: gpt-oss-120b(LLM Model), groq, huggingface, langchain, sentence-transformers, chroma, python")

st.link_button("🚀 Or visit my other GenAI Chatbot APP", "https://sinyuenko-genai-chatbot.streamlit.app/")
st.link_button("🚀 Or visit my other GenAI with CrewAI - Multi-Agents System", "https://sinyuenko-genai-multi-ai-agents-system.streamlit.app/")

st.write("")

# file uploader widget
uploaded_file = st.file_uploader("You can Upload a PDF file", type=["pdf"])

st.write("After the upload is completed, the content will be stored to a vectorDB for LLM to access and use it to answer your question")

st.divider()

if uploaded_file is not None:
    # define save path
    save_path = os.path.join(working_dir, uploaded_file.name)
    # save the file
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    process_document = process_document_to_chroma_db(uploaded_file.name)
    st.info("📄 Document Processed Successfully")

# text widget to get user input
user_question = st.text_area("Ask and give your question to AI about the document's content that you have uploaded")

if st.button("Answer"):

    answer = answer_question(user_question)

    st.markdown("### AI(gpt-oss-120b) Response")
    st.markdown(answer)
