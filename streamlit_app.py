import streamlit as st
from dotenv import load_dotenv

from rag import init_rag, run_query

load_dotenv()

st.set_page_config(page_title="CV RAG UI", page_icon="🧠", layout="wide")

st.title("CV RAG Streamlit Frontend")
st.write("Ask HR questions against CVs stored in Pinecone using the local RAG pipeline.")

if "rag_ready" not in st.session_state:
    st.session_state.rag_ready = False

with st.expander("Configuration status", expanded=True):
    st.write("This frontend uses `rag.py` directly, so the same `.env` values are required.")
    st.write("Required environment variables:")
    st.markdown(
        """
- `PINECONE_API_KEY`
- `PINECONE_INDEX`
- `OPENROUTER_API_KEY`
        """
    )
    if st.session_state.rag_ready:
        st.success("RAG backend is initialized.")
    else:
        st.info("Click the button below to load the RAG backend.")

if not st.session_state.rag_ready:
    if st.button("Initialize RAG backend"):
        try:
            init_rag()
            st.session_state.rag_ready = True
            st.success("RAG backend initialized successfully.")
        except Exception as exc:
            st.error(f"Initialization failed: {exc}")

question = st.text_area("Question", value="Who has Python experience?", height=120)
show_context = st.checkbox("Show retrieved CV context", value=False)
run_query_button = st.button("Run query")

if run_query_button:
    if not question.strip():
        st.warning("Please enter a question first.")
    elif not st.session_state.rag_ready:
        st.warning("Initialize the RAG backend before running a query.")
    else:
        with st.spinner("Running query..."):
            try:
                result = run_query(question.strip(), show_context)
                st.subheader("Answer")
                st.write(result["answer"])

                if show_context and result.get("context"):
                    st.subheader("Retrieved context")
                    st.code(result["context"])
            except Exception as exc:
                st.error(f"Query failed: {exc}")

st.markdown("---")
st.write("If the app does not start, confirm that your `.env` file is present and contains valid API credentials.")
