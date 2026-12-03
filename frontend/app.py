import time

import streamlit as st

from api_client import APIClientError, ask_question, check_backend_health, get_api_base_url

SAMPLE_QUESTIONS = [
    "Which three U.S. companies did NASA select for the Artemis Human Landing System (HLS)?",
    "What launch vehicle will launch JWST and what orbit will it operate in?",
    "Why do researchers run protein crystallization experiments aboard the ISS?",
    "What are the three sets of common technical processes in NPR 7123.1?",
    "What geological formations did the Perseverance rover study in Jezero Crater?",
    "What was the final score of the 2022 FIFA World Cup final? (Out-of-scope test)",
]

FALLBACK_DOCS = [
    "artemis_plan.pdf",
    "iss_reference_guide_2015.pdf",
    "jwst_observatory_status.pdf",
    "mars_2020_jezero_crater_overview.pdf",
    "moon_to_mars_architecture_2025.pdf",
    "nasa_systems_engineering_handbook.pdf",
]


def render_sources(sources: list[str], latency: float | None = None, is_error: bool = False) -> None:
    if sources:
        with st.expander(f"Cited Sources ({len(sources)})", expanded=True):
            for src in sources:
                st.markdown(f"- `{src}`")
    elif not is_error:
        st.caption("No matching source passages passed the grounding threshold.")
    if latency is not None:
        st.caption(f"Response time: {latency:.2f}s")


st.set_page_config(page_title="NASA RAG Document Assistant", page_icon="🚀", layout="wide")

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_question", None)

# --- Sidebar ---
with st.sidebar:
    st.title("🚀 NASA RAG Assistant")
    st.caption("Grounded Q&A over official NASA PDFs (ChromaDB + Ollama).")

    st.subheader("Backend Status")
    indexed_docs = FALLBACK_DOCS
    try:
        st.caption(f"Endpoint: `{get_api_base_url()}`")
        health = check_backend_health()
        st.success("API Online")

        connected = bool(health.get("ollama_connected"))
        model_ready = bool(health.get("ollama_model_ready", connected))
        ollama_status = "Ready" if (connected and model_ready) else ("Model Missing" if connected else "Offline")

        c1, c2 = st.columns(2)
        c1.metric("Chunks", f"{health.get('vector_store_chunks', 0):,}")
        c2.metric("Ollama", ollama_status)
        if connected and not model_ready:
            st.warning(f"Pull the model first: `ollama pull {health.get('ollama_model', 'qwen2.5:1.5b')}`")

        st.caption(f"Embeddings: `{health.get('embedding_model', 'N/A')}`  \nLLM: `{health.get('ollama_model', 'N/A')}`")
        indexed_docs = health.get("documents") or FALLBACK_DOCS
    except APIClientError as err:
        st.error("API Offline")
        st.caption(str(err))

    st.divider()
    st.subheader("Indexed NASA Corpus")
    st.markdown("\n".join(f"- `{doc}`" for doc in indexed_docs))

    st.divider()
    st.subheader("Sample Questions")
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample_q, key=f"sample_{idx}", use_container_width=True):
            st.session_state.pending_question = sample_q.replace(" (Out-of-scope test)", "")

    st.divider()
    if st.button("Clear Chat History", type="secondary", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- Main Chat ---
st.header("NASA Space Exploration & Systems Engineering Assistant")
st.markdown(
    "Ask a question about **Artemis**, **ISS**, **JWST**, **Mars 2020**, **Moon to Mars**, "
    "or the **NASA Systems Engineering Handbook**. Answers are grounded in retrieved passages with page citations."
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []), msg.get("latency_s"), msg.get("is_error", False))

prompt = st.chat_input("Ask a question about the NASA documents...") or st.session_state.pending_question
st.session_state.pending_question = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        t0 = time.time()
        with st.spinner("Retrieving NASA passages and generating a grounded answer..."):
            try:
                result = ask_question(prompt)
                elapsed = time.time() - t0
                st.markdown(result["answer"])
                render_sources(result["sources"], elapsed)
                st.session_state.messages.append(
                    {"role": "assistant", "content": result["answer"], "sources": result["sources"], "latency_s": elapsed}
                )
            except APIClientError as err:
                err_msg = f"Unable to complete your request: {err}"
                st.error(err_msg)
                st.session_state.messages.append({"role": "assistant", "content": err_msg, "sources": [], "is_error": True})
