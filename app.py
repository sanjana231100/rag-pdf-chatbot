import streamlit as st
import hashlib
import os
from src import pipeline
from src.table_ingest import citation_label
from src.hybrid_retriever import chunk_key
from src.reranker import reranker_enabled

st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

st.title("📄 PDF Chatbot")
st.caption("RAG with hybrid search, optional cross-encoder reranking, and citation verification.")


def render_sources(sources, unverified=None):
    seen = set()
    unique_sources = []
    for doc in sources:
        key = chunk_key(doc)
        if key not in seen:
            seen.add(key)
            unique_sources.append(doc)

    if unique_sources:
        with st.expander(f"✅ Verified sources ({len(unique_sources)} chunks)"):
            for i, doc in enumerate(unique_sources):
                if doc.metadata.get("chunk_type") == "table":
                    st.markdown(f"**{citation_label(doc.metadata)}**")
                else:
                    source = os.path.basename(doc.metadata.get("source", "unknown"))
                    page = doc.metadata.get("page", "?")
                    st.markdown(f"**{source} — page {page}**")
                st.caption(doc.page_content[:350] + "...")
                if i < len(unique_sources) - 1:
                    st.divider()

    if unverified:
        with st.expander(f"⚠️ Unverified sources ({len(unverified)} chunks)"):
            st.caption("Retrieved, but support for the answer could not be confirmed.")
            for doc in unverified:
                if doc.metadata.get("chunk_type") == "table":
                    st.markdown(f"**{citation_label(doc.metadata)}**")
                else:
                    source = os.path.basename(doc.metadata.get("source", "unknown"))
                    page = doc.metadata.get("page", "?")
                    st.markdown(f"**{source} — page {page}**")
                st.caption(doc.page_content[:200] + "...")


def render_confidence_bar(confidence):
    if confidence >= 0.75:
        color = "green"
        label = "High"
    elif confidence >= 0.40:
        color = "orange"
        label = "Medium"
    else:
        color = "red"
        label = "Low"
    st.caption(f":{color}[Retrieval confidence: {confidence:.0%} ({label})]")


STAGE_LABELS = {
    "gate": "Scoring retrieval confidence...",
    "rewrite": "Reading the conversation...",
    "retrieval": "Retrieving chunks...",
    "generation": "Writing an answer...",
    "citations": "Verifying citations...",
}


def render_answer(entry, show_debug):
    render_confidence_bar(entry.get("confidence", 0))
    if entry.get("citation_status") in ("error", "timeout"):
        st.caption("⚠️ The citation check did not finish, so no sources were verified.")
    render_sources(entry.get("verified", []), entry.get("unverified", []))
    unsupported = entry.get("unsupported", [])
    if unsupported:
        with st.expander(f"❓ Statements without a supporting source ({len(unsupported)})"):
            for claim in unsupported:
                st.markdown(f"- {claim}")
    if entry.get("unchecked"):
        st.caption(f"The last {entry['unchecked']} statements were not checked.")
    if show_debug and entry.get("debug"):
        with st.expander("🔬 Retrieval debug"):
            st.json(entry["debug"])


def end_session():
    """Drop this visitor's history and private index."""
    pipeline.sessions.delete(st.session_state.get("session_id"))
    for key in ("chunks", "processed_file", "file_digest", "session_id", "active_mode"):
        st.session_state.pop(key, None)
    st.session_state.messages = []
    st.session_state.source_history = []


def start_session(index, active_mode):
    end_session()
    try:
        session = pipeline.sessions.create(index, active_mode)
    except pipeline.SessionsFull as e:
        st.error(str(e))
        st.stop()
    st.session_state.chunks = index.chunks
    st.session_state.processed_file = index.name
    st.session_state.active_mode = active_mode
    st.session_state.session_id = session.id


if st.session_state.get("session_id") and st.session_state.session_id not in pipeline.sessions:
    expired_digest = st.session_state.get("file_digest")
    end_session()
    st.session_state.expired_digest = expired_digest
    st.warning("Your session expired, so the conversation was cleared.")

with st.sidebar:
    st.header("Mode")
    mode = st.radio(
        "Select mode",
        ["📄 Personal document", "🏢 Knowledge base"],
        label_visibility="collapsed"
    )

    st.divider()

    if mode == "📄 Personal document":
        st.subheader("Upload your document")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type="pdf",
            help="Text-based PDFs only."
        )

        if st.session_state.get("active_mode") == "kb" or \
                (uploaded_file is None and st.session_state.get("active_mode") == "personal"):
            end_session()

        if uploaded_file is None:
            st.session_state.pop("expired_digest", None)
        else:
            digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
            if st.session_state.get("expired_digest") == digest:
                if st.button("Load this document again"):
                    st.session_state.pop("expired_digest")
                else:
                    st.info("This document was unloaded after the session expired.")
                    st.stop()
            st.session_state.pop("expired_digest", None)
            if st.session_state.get("file_digest") != digest or \
                    st.session_state.get("processed_file") != os.path.basename(uploaded_file.name):
                end_session()

                with st.spinner("Reading the PDF and building the index..."):
                    try:
                        uploaded_file.seek(0)
                        index = pipeline.index_upload(uploaded_file, uploaded_file.name)
                    except ValueError as e:
                        st.error(str(e))
                        st.stop()

                start_session(index, "personal")
                st.session_state.file_digest = digest

                st.success(f"Ready! {len(index.chunks)} chunks indexed.")

        if st.session_state.get("active_mode") == "personal":
            st.divider()
            st.metric("Chunks indexed", len(st.session_state.chunks))
            st.caption(f"📄 {st.session_state.processed_file}")

    else:
        st.subheader("Knowledge base")
        st.session_state.pop("expired_digest", None)

        if st.session_state.get("active_mode") != "kb":
            end_session()
            with st.spinner("Loading knowledge base..."):
                index = pipeline.knowledge_base()

            if index is None:
                st.error("Knowledge base not found.")
                st.info(
                    "The sample handbook index is missing. From the project root:\n"
                    "```\npython scripts/seed_knowledge_base.py\n```"
                )
                st.stop()
            start_session(index, "kb")
            st.success(f"Loaded — {len(index.chunks)} chunks ready.")

        st.divider()
        st.metric("Chunks indexed", len(st.session_state.chunks))

    st.divider()
    st.subheader("Pipeline")
    st.caption("🔍 Hybrid: semantic + BM25")
    st.caption("🎯 Reranker: on" if reranker_enabled() else "🎯 Reranker: off")
    st.caption("✅ Citations: LLM-as-judge")
    st.caption("📊 Confidence scoring")

    st.divider()

    show_debug = st.toggle("Show retrieval debug", value=False)

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.source_history = []
        pipeline.clear_history(st.session_state.get("session_id"))
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "source_history" not in st.session_state:
    st.session_state.source_history = []

if "session_id" not in st.session_state:
    if mode == "📄 Personal document":
        st.info("👈 Upload a PDF in the sidebar to get started.")
    else:
        st.info("👈 Loading knowledge base...")
    st.stop()

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message["role"] == "assistant":
            source_index = i // 2
            if source_index < len(st.session_state.source_history):
                render_answer(st.session_state.source_history[source_index], show_debug)

if question := st.chat_input("Ask something about your document..."):

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        status = st.empty()
        status.caption(STAGE_LABELS["gate"])
        try:
            session = pipeline.sessions.get(st.session_state.session_id)
            if session is None:
                raise pipeline.SessionClosed()
            result = pipeline.answer(session, question, on_stage=lambda name: status.caption(STAGE_LABELS[name]))
        except pipeline.SessionClosed:
            st.rerun()
        except (pipeline.PipelineTimeout, pipeline.SessionBusy) as e:
            status.empty()
            st.error(f"{e} Please try again.")
            st.stop()
        status.empty()

        debug_info = {"confidence": result["confidence"], "fallback": result["is_fallback"],
                      "model_calls": result["model_calls"], "timings_ms": result["timings_ms"]}
        if not result["is_fallback"]:
            debug_info.update(chunks_retrieved=len(result["source_documents"]),
                              verified=len(result["verified_sources"]),
                              unverified=len(result["unverified_sources"]),
                              verification_rate=result["verification_rate"],
                              citation_status=result["citation_status"])
        entry = {
            "verified": result["verified_sources"],
            "unverified": result["unverified_sources"],
            "unsupported": result["unsupported_claims"],
            "unchecked": result["unchecked_claims"],
            "citation_status": result["citation_status"],
            "confidence": result["confidence"],
            "debug": debug_info
        }
        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
        st.session_state.source_history.append(entry)

        st.write(result["answer"])
        render_answer(entry, show_debug)
