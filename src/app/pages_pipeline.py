"""
Pipeline transparency pages: Dataset Governance & EDA, Tokenizer Lab & Comparison,
and Architecture, Training Curves & Provenance.
"""

import math
import os
from typing import Any, Dict

import pandas as pd
import streamlit as st
import torch

from src.app.helpers import (
    compute_tokenizer_metrics,
    load_json_file,
    load_jsonl_file,
    load_text_file,
    load_yaml_file,
    verify_causal_mask_live,
    verify_checkpoint_integrity,
)
from src.safety.redaction import redact_sensitive_info


def render_dataset_page() -> None:
    """Render Page 4: Dataset Governance, Provenance, Leakage Audit, SFT & Dataset Card."""
    st.markdown('<div class="main-title">Dataset Engineering, Governance & EDA</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Source licenses, SHA-256 provenance, PII scrubbing, deduplication similarity, 0% leakage split audit, and SFT dataset inspection.</div>',
        unsafe_allow_html=True,
    )

    tab_src, tab_clean, tab_sft, tab_card = st.tabs([
        "📜 Source Register & Licenses",
        "🧹 Cleaning, Dedup & Leakage Audit",
        "📦 Splits & SFT Data",
        "🪪 Dataset Card",
    ])

    with tab_src:
        raw_manifest = load_json_file("data/manifests/raw_data_manifest.json", default=[]) or []
        if raw_manifest:
            df_raw = pd.DataFrame(raw_manifest)
            c1, c2, c3 = st.columns(3)
            c1.metric("Approved Sources", len(df_raw))
            c2.metric("Total Words", f"{int(df_raw['word_count'].sum()):,}")
            c3.metric("Total Characters", f"{int(df_raw['char_count'].sum()):,}")
            st.dataframe(df_raw, use_container_width=True, hide_index=True)

        data_cfg = load_yaml_file("configs/data.yaml", default={}) or {}
        if data_cfg:
            with st.expander("View `configs/data.yaml` Governance Policy"):
                st.json(data_cfg)

    with tab_clean:
        clean_rep = load_json_file("data/manifests/cleaning_report.json", default=[]) or []
        dedup_rep = load_json_file("data/manifests/deduplication_report.json", default={}) or {}
        split_rep = load_json_file("data/manifests/data_split_manifest.json", default={}) or {}

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cleaned Valid Docs", f"{sum(1 for x in clean_rep if x.get('is_valid'))}/{len(clean_rep)}")
        c2.metric("Dedup Kept / Dropped", f"{dedup_rep.get('kept_documents', 0)} / {dedup_rep.get('dropped_documents', 0)}")
        c3.metric("Val Leakage Rate", f"{split_rep.get('val_leakage_audit', {}).get('leakage_rate', 0.0):.2%}")
        c4.metric("Test Leakage Rate", f"{split_rep.get('test_leakage_audit', {}).get('leakage_rate', 0.0):.2%}")

        if clean_rep:
            st.markdown("##### Document Cleaning Verification")
            st.dataframe(pd.DataFrame(clean_rep), use_container_width=True, hide_index=True)

        if dedup_rep.get("pairwise_comparisons"):
            st.markdown("##### Pairwise Document Similarity (Deduplication Audit)")
            st.dataframe(pd.DataFrame(dedup_rep["pairwise_comparisons"]), use_container_width=True, hide_index=True)

        st.markdown("##### Live PII Redaction Verification (`src/safety/redaction.py`)")
        pii_sample = st.text_input(
            "Test text with email/phone PII:",
            value="Student Rahul (rahul.tybtech@college.edu, +91-9876543210) submitted Assignment A4.",
        )
        st.code(redact_sensitive_info(pii_sample), language="text")

    with tab_sft:
        split_rep = load_json_file("data/manifests/data_split_manifest.json", default={}) or {}
        if split_rep:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Passages", split_rep.get("total_passages", 0))
            c2.metric("Train (80%)", split_rep.get("train_passages", 0))
            c3.metric("Validation (10%)", split_rep.get("val_passages", 0))
            c4.metric("Test (10%)", split_rep.get("test_passages", 0))

        split_rows = []
        for split_name, path in [
            ("Train", "data/processed/train.txt"),
            ("Validation", "data/processed/val.txt"),
            ("Test", "data/processed/test.txt"),
        ]:
            txt = load_text_file(path)
            split_rows.append({
                "Split": split_name,
                "Path": path,
                "Lines": len(txt.splitlines()),
                "Words": len(txt.split()),
                "Characters": len(txt),
            })
        st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)

        sft_records = load_jsonl_file("data/processed/sft_data.jsonl")
        st.markdown(f"##### SFT Instruction Records (`data/processed/sft_data.jsonl`: {len(sft_records)} records)")
        if sft_records:
            st.dataframe(pd.DataFrame(sft_records), use_container_width=True, hide_index=True)

    with tab_card:
        card_md = load_text_file("data/manifests/DATASET_CARD.md", "Dataset card not found.")
        st.markdown(card_md)


def render_tokenizer_page(components: Dict[str, Any]) -> None:
    """Render Page 5: Live Tokenizer Playground, BPE vs WordPiece Metrics, and Special Tokens."""
    st.markdown('<div class="main-title">Tokenizer Design, Comparison & Playground</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">Live encode/decode round-trip testing, fertility, chars-per-token, unknown rate, and domain term fragmentation (Section 9 & 28).</div>',
        unsafe_allow_html=True,
    )

    tab_live, tab_bench, tab_special = st.tabs([
        "🧪 Live Tokenizer Playground",
        "📊 BPE vs WordPiece Benchmark",
        "🏷️ Special Tokens & Config",
    ])

    domain_terms = [
        "backpropagation", "hyperparameter", "cross-entropy", "Transformer",
        "regularization", "eigenvalues", "AdamW", "autoencoder",
        "scikit-learn", "dimensionality", "overfitting", "multiclass",
    ]

    with tab_live:
        sample_preset = st.selectbox(
            "Load Sample Input Type (Section 9.1):",
            [
                "Domain Prose & Terminology",
                "Mathematical Formula",
                "Python Code Snippet",
                "Markdown Table Row",
            ],
        )
        preset_texts = {
            "Domain Prose & Terminology": (
                "Backpropagation computes gradients via the chain rule, while regularization and "
                "hyperparameter tuning prevent overfitting in Transformer models."
            ),
            "Mathematical Formula": "Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k) + M) V; L = -sum(y * log(p))",
            "Python Code Snippet": "optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)",
            "Markdown Table Row": "| M4_Full_Agentic | 73.68% | 0 | 1.0 |",
        }
        test_text = st.text_area("Input Text to Tokenize:", value=preset_texts[sample_preset], height=90)

        tok_map = components["tokenizers_map"]
        rows = []
        details = {}
        for name, tok in tok_map.items():
            m = compute_tokenizer_metrics(tok, test_text, domain_terms=domain_terms)
            details[name] = m
            rows.append({
                "Tokenizer": name,
                "Vocab Size": tok.get_vocab_size(),
                "Tokens": m["token_count"],
                "Fertility (tokens/word)": m["fertility"],
                "Chars / Token": m["chars_per_token"],
                "Unknown Rate": m["unk_rate"],
                "Round-Trip Match": "✅" if m["round_trip_match"] else "❌",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        chosen_tok = st.selectbox("Inspect Token Breakdown & Round-Trip For:", list(tok_map.keys()))
        dm = details[chosen_tok]
        st.markdown("**Token Pieces:**")
        st.code(" | ".join(dm["tokens"]), language="text")
        st.markdown("**Decoded Round-Trip Output:**")
        st.code(dm["decoded"], language="text")
        st.markdown("**Domain Term Fragmentation (Live):**")
        st.dataframe(pd.DataFrame(dm["term_fragmentation"]), use_container_width=True, hide_index=True)

    with tab_bench:
        comp = load_json_file("reports/tables/tokenizer_comparison.json", default={}) or {}
        if comp:
            bpe = comp.get("Configuration_A_BPE", {})
            wp = comp.get("Configuration_B_WordPiece", {})
            summary_df = pd.DataFrame([
                {
                    "Configuration": "Config A: Byte-Level BPE",
                    "Vocab Size": bpe.get("vocab_size"),
                    "Test Tokens": bpe.get("test_tokens"),
                    "Chars/Token": bpe.get("chars_per_token"),
                    "Avg Subwords / Domain Term": bpe.get("avg_subwords_per_domain_term"),
                    "Round-Trip": bpe.get("round_trip_success"),
                },
                {
                    "Configuration": "Config B: WordPiece",
                    "Vocab Size": wp.get("vocab_size"),
                    "Test Tokens": wp.get("test_tokens"),
                    "Chars/Token": wp.get("chars_per_token"),
                    "Avg Subwords / Domain Term": wp.get("avg_subwords_per_domain_term"),
                    "Round-Trip": wp.get("round_trip_success"),
                },
            ])
            st.dataframe(summary_df, use_container_width=True, hide_index=True)
            st.info(f"**Recorded Winner:** `{comp.get('winner')}` — {comp.get('justification')}")

            bpe_frag = bpe.get("domain_fragmentation", {})
            wp_frag = wp.get("domain_fragmentation", {})
            frag_rows = []
            for term in sorted(set(bpe_frag.keys()) | set(wp_frag.keys())):
                frag_rows.append({
                    "Term": term,
                    "BPE Token Count": bpe_frag.get(term, {}).get("token_count", 0),
                    "WordPiece Token Count": wp_frag.get(term, {}).get("token_count", 0),
                })
            frag_df = pd.DataFrame(frag_rows).set_index("Term")
            st.markdown("##### Subword Fragmentation per Domain Term")
            st.bar_chart(frag_df)

    with tab_special:
        tok = components["tokenizer"]
        tok_cfg = load_yaml_file("configs/tokenizer.yaml", default={}) or {}
        specials = tok_cfg.get("special_tokens", {})
        spec_rows = [
            {
                "Role": role,
                "Token": token_str,
                "Token ID": tok.token_to_id(token_str),
            }
            for role, token_str in specials.items()
        ]
        st.dataframe(pd.DataFrame(spec_rows), use_container_width=True, hide_index=True)
        with st.expander("View `configs/tokenizer.yaml`"):
            st.json(tok_cfg)


def render_architecture_page(components: Dict[str, Any]) -> None:
    """Render Page 6: Architecture, Live Causal Mask Proof, Checkpoints, Training Curves & Model Card."""
    st.markdown('<div class="main-title">Transformer Architecture, Training & Provenance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-title">From-scratch weight accounting, live causal-mask proof, SHA-256 checkpoint verification, pretraining/SFT curves, and Model Card.</div>',
        unsafe_allow_html=True,
    )

    tab_arch, tab_ckpt, tab_curves, tab_card = st.tabs([
        "🧱 Architecture & Live Tests",
        "🔒 Checkpoints & SHA-256",
        "📉 Pretraining & SFT Curves",
        "📄 Model Card",
    ])

    with tab_arch:
        m1 = components["m1"]
        counts = m1.count_parameters()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Parameters", f"{counts['total_parameters']:,}")
        c2.metric("Embedding Params", f"{counts['embedding_parameters']:,}")
        c3.metric("Transformer Layers", f"{counts['transformer_layers_parameters']:,}")
        tied = m1.lm_head.weight is m1.token_embeddings.weight
        c4.metric("Weight Tying", "Verified Active" if tied else "Untied")

        st.markdown("##### Live Scratch & Architecture Verification (Section 10.3 & 28)")
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🔬 Run Live Causal Mask Proof", type="primary"):
                proof = verify_causal_mask_live(m1, components["device"])
                if proof["passed"]:
                    st.success(
                        f"Causal Mask PASSED! Changing the last token changed earlier-position logits by "
                        f"`{proof['max_earlier_logit_diff']:.2e}` (< 1e-5), while final-position logit diff was "
                        f"`{proof['last_position_logit_diff']:.4f}`."
                    )
                else:
                    st.error(f"Causal Mask check failed: max diff = {proof['max_earlier_logit_diff']}")

        with col_btn2:
            m0_meta = load_json_file("artifacts/checkpoints/m0_random_metadata.json", default={}) or {}
            v_m0 = m0_meta.get("config", {}).get("vocab_size", components["m0"].vocab_size)
            theo_loss = round(math.log(v_m0), 4)
            actual_loss = m0_meta.get("train_loss", "N/A")
            st.info(
                f"**Random Init Evidence (`M0`):** Theoretical initial cross-entropy "
                f"`ln({v_m0}) = {theo_loss}` vs recorded `m0_random` loss `{actual_loss}`."
            )

        model_cfg = load_yaml_file("configs/model.yaml", default={}) or {}
        train_cfg = load_yaml_file("configs/train.yaml", default={}) or {}
        cfg_c1, cfg_c2 = st.columns(2)
        with cfg_c1:
            with st.expander("Model Configuration (`configs/model.yaml`)", expanded=True):
                st.json(model_cfg)
        with cfg_c2:
            with st.expander("Training Configuration (`configs/train.yaml`)", expanded=True):
                st.json(train_cfg)

    with tab_ckpt:
        ckpt_specs = [
            ("M0 (Random Baseline)", "artifacts/checkpoints/m0_random.pt", "artifacts/checkpoints/m0_random_metadata.json"),
            ("M1 (Pretrained)", "artifacts/checkpoints/m1_pretrained.pt", "artifacts/checkpoints/m1_pretrained_metadata.json"),
            ("M2 (SFT Instruction Tuned)", "artifacts/checkpoints/m2_sft.pt", "artifacts/checkpoints/m2_sft_metadata.json"),
        ]
        for title, ckpt_path, meta_path in ckpt_specs:
            info = verify_checkpoint_integrity(ckpt_path, meta_path)
            meta = info["metadata"]
            status_tag = "SHA-256 Match" if info["hash_matches"] else "Re-saved weights differ from metadata snapshot"
            st.markdown(f"**{title} — `{ckpt_path}`** ({status_tag})")
            st.code(
                f"Live File SHA-256:     {info['actual_sha256']}\n"
                f"Metadata Card SHA-256: {info['recorded_sha256']}\n"
                f"Step / Epoch:          {meta.get('step', 'N/A')} / {meta.get('epoch', 'N/A')}\n"
                f"Train Loss / Val Loss: {meta.get('train_loss', 'N/A')} / {meta.get('val_loss', 'N/A')}\n"
                f"Val Perplexity:        {meta.get('val_ppl', 'N/A')}",
                language="text",
            )

    with tab_curves:
        st.markdown("##### Pretraining Progress (`reports/pretrain_metrics.csv`)")
        if os.path.exists("reports/pretrain_metrics.csv"):
            df_pre = pd.read_csv("reports/pretrain_metrics.csv")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Train vs Validation Loss**")
                st.line_chart(df_pre.set_index("step")[["train_loss", "val_loss"]])
            with c2:
                st.markdown("**Validation Perplexity (`val_ppl`)**")
                st.line_chart(df_pre.set_index("step")[["val_ppl"]])
            with st.expander("Pretraining Metrics Table"):
                st.dataframe(df_pre, use_container_width=True, hide_index=True)

        st.markdown("##### Supervised Fine-Tuning Progress (`reports/sft_metrics.csv`)")
        if os.path.exists("reports/sft_metrics.csv"):
            df_sft = pd.read_csv("reports/sft_metrics.csv")
            st.line_chart(df_sft.set_index("step")[["train_loss", "val_loss"]])
            with st.expander("SFT Metrics Table"):
                st.dataframe(df_sft, use_container_width=True, hide_index=True)

    with tab_card:
        st.markdown(load_text_file("artifacts/model_card/MODEL_CARD.md", "Model card not found."))
