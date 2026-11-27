import time

import streamlit as st

from api_client import (
    APIClientError,
    ask_question,
    check_backend_health,
    get_api_base_url,
)

SAMPLE_QUESTIONS = [
    "Which three U.S. companies did NASA select for the Artemis Human Landing System (HLS)?",
    "What launch vehicle will launch JWST and what orbit will it operate in?",
    "Why do researchers run protein crystallization experiments aboard the ISS?",
    "What are the three sets of common technical processes in NPR 7123.1?",
    "What geological formations did the Perseverance rover study in Jezero Crater?",
    "What was the final score of the 2022 FIFA World Cup final? (Out-of-scope test)",
]

st.set_page_config(
    page_title="NASA RAG Document Assistant",
    page_icon="🚀",
    layout="wide",
)

# --- Session State ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# --- Sidebar ---
with st.sidebar:
    st.title("🚀 NASA RAG Assistant")
    st.caption("Grounded Q&A over official NASA PDFs powered by ChromaDB + local Ollama.")

    st.subheader("Backend Status")
    try:
        api_url = get_api_base_url()
        st.caption(f"Endpoint: `{api_url}`")
        health = check_backend_health()
        st.success("API Online")
        col1, col2 = st.columns(2)
        col1.metric("Chunks", f"{health.get('vector_store_chunks', 0):,}")
        col2.metric("Ollama", "Connected" if health.get("ollama_connected") else "Offline")
        st.caption(
            f"Embeddings: `{health.get('embedding_model', 'N/A')}`  \n"
            f"LLM: `{health.get('ollama_model', 'N/A')}`"
        )
    except APIClientError as err:
        st.error("API Offline")
        st.caption(str(err))

    st.divider()
    st.subheader("Indexed NASA Corpus")
    st.markdown(
        "- `artemis_plan.pdf` (74 pp.)\n"
        "- `iss_reference_guide_2015.pdf` (116 pp.)\n"
        "- `jwst_observatory_status.pdf` (36 pp.)\n"
        "- `mars_2020_jezero_crater_overview.pdf` (2 pp.)\n"
        "- `moon_to_mars_architecture_2025.pdf` (10 pp.)\n"
        "- `nasa_systems_engineering_handbook.pdf` (297 pp.)"
    )

    st.divider()
    st.subheader("Sample Questions")
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        clean_q = sample_q.replace(" (Out-of-scope test)", "")
        if st.button(sample_q, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_question = clean_q

    st.divider()
    if st.button("Clear Chat History", type="secondary", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat Interface ---
st.header("NASA Space Exploration & Systems Engineering Assistant")
st.markdown(
    "Ask a question about **Artemis**, **ISS**, **JWST**, **Mars 2020 Perseverance**, "
    "**Moon to Mars**, or the **NASA Systems Engineering Handbook**. "
    "Answers are strictly grounded in retrieved document passages with cited page numbers."
)

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            sources = msg.get("sources", [])
            latency = msg.get("latency_s")
            if sources:
                with st.expander(f"Cited Sources ({len(sources)})", expanded=True):
                    for src in sources:
                        st.markdown(f"- `{src}`")
            elif msg.get("is_error"):
                pass
            else:
                st.caption("No matching source passages passed the grounding threshold.")
            if latency is not None:
                st.caption(f"Response time: {latency:.2f}s")

# Accept either typed input or clicked sample button
user_input = st.chat_input("Ask a question about the NASA documents...")
prompt = user_input or st.session_state.pending_question
st.session_state.pending_question = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        t0 = time.time()
        with st.spinner("Retrieving relevant NASA passages and generating a grounded answer..."):
            try:
                result = ask_question(prompt)
                elapsed = time.time() - t0
                answer = result["answer"]
                sources = result["sources"]

                st.markdown(answer)
                if sources:
                    with st.expander(f"Cited Sources ({len(sources)})", expanded=True):
                        for src in sources:
                            st.markdown(f"- `{src}`")
                else:
                    st.caption("No matching source passages passed the grounding threshold.")
                st.caption(f"Response time: {elapsed:.2f}s")

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "latency_s": elapsed,
                        "is_error": False,
                    }
                )
            except APIClientError as err:
                error_msg = f"Unable to complete your request: {err}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_msg,
                        "sources": [],
                        "is_error": True,
                    }
                )
