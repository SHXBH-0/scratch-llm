"""
Domain-Specific LLM from Scratch with Agentic AI - Interactive Streamlit Application.
Complete 150-Mark TY BTech Major Project dashboard covering:
Chat & Agent Traces, Model Arena & Human Rubric, Knowledge Base & Ad-Hoc RAG,
Dataset Governance & EDA, Tokenizer Lab, Scratch Architecture & Training Curves,
Agentic Tools Sandbox, Security & Pytest Verification, Evaluation/Ablations/Statistics,
and 150-Mark Rubric, Demo Protocol & Viva Guide.
"""

import streamlit as st

from src.app.helpers import load_all_system_components
from src.app.pages_core import render_arena_page, render_chat_page, render_rag_page
from src.app.pages_eval import (
    render_evaluation_page,
    render_security_tests_page,
    render_tools_sandbox_page,
    render_viva_rubric_page,
)
from src.app.pages_pipeline import (
    render_architecture_page,
    render_dataset_page,
    render_tokenizer_page,
)

st.set_page_config(
    page_title="Domain LLM & Agentic AI Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 800;
        background: linear-gradient(90deg, #3B82F6, #8B5CF6, #EC4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.02rem;
        color: #94A3B8;
        margin-bottom: 1.3rem;
    }
    .citation-tag {
        display: inline-block;
        background-color: #1E3A8A;
        color: #93C5FD;
        padding: 3px 8px;
        border-radius: 4px;
        font-size: 0.8rem;
        margin-right: 5px;
    }
</style>
""", unsafe_allow_html=True)

components = load_all_system_components()
m1 = components["m1"]
param_counts = m1.count_parameters()

PAGES = {
    "💬 Multi-Model & Agent Chat": lambda: render_chat_page(components),
    "⚔️ Side-by-Side Model Arena": lambda: render_arena_page(components),
    "📚 Knowledge Base & RAG": lambda: render_rag_page(components),
    "🗂️ Dataset Governance & EDA": render_dataset_page,
    "🔤 Tokenizer Lab & Comparison": lambda: render_tokenizer_page(components),
    "🧠 Architecture, Training & Provenance": lambda: render_architecture_page(components),
    "🧮 Agentic Tools & ML Sandbox": render_tools_sandbox_page,
    "🛡️ Security, Guardrails & Tests": render_security_tests_page,
    "📊 Evaluation, Ablations & Error Analysis": render_evaluation_page,
    "🎓 Viva, 150-Mark Rubric & Checklist": lambda: render_viva_rubric_page(components),
}

with st.sidebar:
    st.markdown("### 🧠 ML Education Assistant")
    st.markdown("**Domain-Specific LLM From Scratch**")
    st.caption("150-Mark Major Project | TY BTech")

    st.markdown("---")
    selected_page = st.radio("Navigation", list(PAGES.keys()))

    st.markdown("---")
    st.markdown("### ⚙️ System Status")
    st.markdown(f"- **Compute Device:** `{components['device']}`")
    st.markdown(f"- **M1/M2 Parameters:** `{param_counts['total_parameters']:,}`")
    st.markdown(f"- **Tokenizer Vocab:** `{components['tokenizer'].get_vocab_size():,}` (Model `{m1.vocab_size:,}`)")
    st.markdown(f"- **Layers / Heads:** `{m1.n_layers} / {m1.n_heads}`")
    st.markdown(f"- **Context Length:** `{m1.max_seq_len} tokens`")
    st.markdown("- **Safety Guardrails:** `Active 🛡️`")

PAGES[selected_page]()
