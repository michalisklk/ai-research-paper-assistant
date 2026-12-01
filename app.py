import streamlit as st
from ingestion import index_pdf
from advanced_rag import contextualize_question
from main import (
    llm,
    embeddings,
    load_db,
    create_retriever,
    answer_question,
    advanced_answer_question
)

st.set_page_config(
    page_title="AI Research Paper Assistant",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def initialize_database():
    return load_db(embeddings)


database = initialize_database()
retriever = create_retriever(database)

st.title("📚 AI Research Paper Assistant")
st.caption("Research, explore and understand scientific papers.")


with st.sidebar:

    st.header("Settings")
    
    mode = st.radio(
        "Select RAG pipeline",
        ["Basic RAG", "Advanced RAG"],
        index=1
    )

    st.divider()

    st.subheader("Document Management")

    uploaded_files = st.file_uploader(
        "Upload scientific papers",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("Index documents", disabled=not uploaded_files):

        for uploaded_file in uploaded_files:

            try:
                with st.spinner(f"Indexing {uploaded_file.name}..."):

                    added = index_pdf(
                        uploaded_file,
                        database
                    )

                if added > 0:
                    st.success(
                        f"{uploaded_file.name}: {added} chunks added"
                    )
                else:
                    st.info(
                        f"{uploaded_file.name} is already indexed"
                    )

            except Exception:
                st.error(f"Could not index {uploaded_file.name}")

    st.divider()
    st.metric(
        "Indexed chunks",
        len(database.get()["ids"])
        
    )

    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(result):

    if result.get("sources"):

        with st.expander("📄 Scientific sources"):

            for source in result["sources"]:
                st.text(
                    f'[{source["id"]}] {source["paper"]} '
                    f'— PDF page {source["page"]}'
                )

    if result.get("invalid_citations"):
        st.warning("Invalid citations detected.")


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if "result" in message:
            st.caption(message["mode"])
            show_sources(message["result"])


question = st.chat_input("Ask a question about scientific papers...")


if question:
    history = st.session_state.messages[-6:]

    standalone_question = contextualize_question(
        question, history, llm
    )
    standalone_question = contextualize_question(
        question,
        st.session_state.messages,
        llm
    )

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching scientific papers..."):

            if mode == "Basic RAG":
                result = answer_question(
                    llm, standalone_question, retriever, history
                )

            else:
                result = advanced_answer_question(
                    llm, standalone_question, database, history
                )

        st.markdown(result["response"])
        st.caption(mode)
        show_sources(result)

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"],
        "result": result,
        "mode": mode
    })