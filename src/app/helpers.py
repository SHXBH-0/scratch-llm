"""
Shared helper utilities for the Domain-Specific LLM & Agentic AI Streamlit app.
Provides safe artifact loaders, checkpoint reconciliation, live verification tests,
tokenizer metrics, ad-hoc document RAG, and bootstrap statistical helpers.
"""

import json
import os
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
import torch
import yaml
from tokenizers import Tokenizer

from src.agent.planner import DomainAgent
from src.model.generation import generate
from src.model.transformer import DecoderOnlyTransformer
from src.retrieval.embed import DomainVectorizer
from src.retrieval.rerank import LexicalReranker
from src.retrieval.retrieve import KnowledgeRetriever
from src.safety.policy import check_prompt_safety
from src.training.checkpoint import compute_sha256, load_checkpoint


def load_json_file(path: str, default: Any = None) -> Any:
    """Safely load a JSON file if it exists."""
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_yaml_file(path: str, default: Any = None) -> Any:
    """Safely load a YAML configuration file if it exists."""
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_text_file(path: str, default: str = "") -> str:
    """Safely read a UTF-8 text or markdown file."""
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def load_jsonl_file(path: str) -> List[Dict[str, Any]]:
    """Safely load records from a JSONL file."""
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_transformer_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    fallback_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[DecoderOnlyTransformer, Dict[str, Any]]:
    """Load a DecoderOnlyTransformer from either a wrapped dict checkpoint or a raw state_dict."""
    ckpt, _ = load_checkpoint(checkpoint_path, map_location=device)
    valid_args = {
        "vocab_size", "max_seq_len", "d_model", "n_layers",
        "n_heads", "d_ff", "dropout", "bias", "eps", "tie_weights",
    }
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        raw_cfg = ckpt.get("config", {})
    else:
        state_dict = ckpt
        raw_cfg = {}

    cfg = dict(fallback_cfg or {})
    cfg.update({k: v for k, v in raw_cfg.items() if k in valid_args})

    # Infer tensor-shape-critical dimensions directly from state_dict when raw weights are stored.
    if "token_embeddings.weight" in state_dict:
        cfg["vocab_size"], cfg["d_model"] = state_dict["token_embeddings.weight"].shape
    if "position_embeddings.weight" in state_dict:
        cfg["max_seq_len"] = state_dict["position_embeddings.weight"].shape[0]
    if "blocks.0.ffn.fc1.weight" in state_dict:
        cfg["d_ff"] = state_dict["blocks.0.ffn.fc1.weight"].shape[0]
    layer_indices = {
        int(k.split(".")[1])
        for k in state_dict
        if k.startswith("blocks.") and k.split(".")[1].isdigit()
    }
    if layer_indices:
        cfg["n_layers"] = max(layer_indices) + 1

    model = DecoderOnlyTransformer(**cfg).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, cfg


@st.cache_resource
def load_all_system_components() -> Dict[str, Any]:
    """Load tokenizers, M0/M1/M2 checkpoints, RAG retriever, reranker, and ReAct agent."""
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = Tokenizer.from_file("artifacts/tokenizer/tokenizer.json")
    tokenizers_map: Dict[str, Tokenizer] = {"Active (artifacts/tokenizer/tokenizer.json)": tokenizer}
    for label, path in [
        ("BPE (bpe_4k)", "artifacts/tokenizer/bpe_4k/tokenizer.json"),
        ("WordPiece (wordpiece_4k)", "artifacts/tokenizer/wordpiece_4k/tokenizer.json"),
    ]:
        if os.path.exists(path):
            tokenizers_map[label] = Tokenizer.from_file(path)

    m0, cfg0 = load_transformer_from_checkpoint("artifacts/checkpoints/m0_random.pt", device)
    m1, cfg1 = load_transformer_from_checkpoint("artifacts/checkpoints/m1_pretrained.pt", device, cfg0)
    m2, _ = load_transformer_from_checkpoint("artifacts/checkpoints/m2_sft.pt", device, cfg1)

    retriever = KnowledgeRetriever()
    reranker = LexicalReranker()
    agent = DomainAgent(max_steps=5)

    return {
        "device": device,
        "tokenizer": tokenizer,
        "tokenizers_map": tokenizers_map,
        "m0": m0,
        "m1": m1,
        "m2": m2,
        "retriever": retriever,
        "reranker": reranker,
        "agent": agent,
        "config": cfg1,
    }


def generate_response(
    components: Dict[str, Any],
    model: DecoderOnlyTransformer,
    prompt: str,
    max_tokens: int = 120,
    temp: float = 0.0,
) -> str:
    """Generate newly sampled tokens from a scratch Transformer while clamping out-of-vocab IDs."""
    tok = components["tokenizer"]
    enc = tok.encode(f"<|user|>\n{prompt}\n<|assistant|>\n")
    unk_id = tok.token_to_id("<|unk|>")
    fallback_id = unk_id if unk_id is not None and unk_id < model.vocab_size else 0
    safe_ids = [tid if tid < model.vocab_size else fallback_id for tid in enc.ids]
    inp = torch.tensor([safe_ids], dtype=torch.long, device=components["device"])
    stop_id = tok.token_to_id("<|endoftext|>") or 0
    with torch.no_grad():
        out = generate(model, inp, max_new_tokens=max_tokens, temperature=temp, stop_token_ids=[stop_id])
    new_token_ids = out[0, inp.shape[1] :].tolist()
    decoded = tok.decode(new_token_ids).replace("<|endoftext|>", "").strip()
    return decoded or "[EOS — no additional tokens generated]"


def run_system_stage(
    components: Dict[str, Any],
    stage_label: str,
    prompt: str,
    temperature: float = 0.2,
    session_state: Any = None,
) -> Dict[str, Any]:
    """Execute one of M0..M4 and return answer, trace, citations, safety, and latency in ms."""
    start = time.perf_counter()
    trace_data: List[Dict[str, Any]] = []
    citations: List[str] = []
    safety_passed = True
    refusal = False

    if stage_label.startswith("M4"):
        resp = components["agent"].run(prompt, session_state=session_state)
        answer = resp.final_answer
        trace_data = [s.model_dump() for s in resp.trace]
        citations = resp.citations
        safety_passed = resp.safety_passed
        refusal = resp.refusal
    elif stage_label.startswith("M3"):
        chunks = components["retriever"].retrieve(prompt, top_k=5)
        chunks = components["reranker"].rerank(prompt, chunks, top_n=2)
        context_str = components["retriever"].format_grounded_context(chunks)
        grounded_prompt = f"Context:\n{context_str}\n\nQuestion: {prompt}"
        m2_out = generate_response(components, components["m2"], grounded_prompt, temp=temperature)
        if chunks:
            citations = [c["citation"] for c in chunks]
            evidence_lines = "\n\n".join(
                f"- **{c['citation']}** *(Score: {c.get('fused_score', c['score'])})*: {c['text']}"
                for c in chunks
            )
            answer = (
                f"**Retrieved Course Evidence (RAG):**\n{evidence_lines}\n\n"
                f"**M2 Scratch Model Output (3.46M):**\n`{m2_out}`\n\n"
                f"**Grounded Citations:** {', '.join(citations)}"
            )
        else:
            answer = (
                f"No matching course passage exceeded the retrieval threshold.\n\n"
                f"**M2 Scratch Model Output (3.46M):**\n`{m2_out}`"
            )
    elif stage_label.startswith("M2"):
        raw = generate_response(components, components["m2"], prompt, temp=temperature)
        answer = f"**M2 Scratch Model Output (3.46M SFT, no RAG/tools):**\n`{raw}`"
    elif stage_label.startswith("M1"):
        raw = generate_response(components, components["m1"], prompt, temp=temperature)
        answer = f"**M1 Scratch Model Output (3.46M Pretrained, no SFT/RAG):**\n`{raw}`"
    else:
        raw = generate_response(components, components["m0"], prompt, temp=temperature)
        answer = f"**M0 Untrained Random Baseline Output:**\n`{raw}`"

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return {
        "answer": answer,
        "trace": trace_data,
        "citations": citations,
        "safety_passed": safety_passed,
        "refusal": refusal,
        "latency_ms": latency_ms,
    }


def compute_tokenizer_metrics(
    tokenizer: Tokenizer,
    text: str,
    domain_terms: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute Section 9.2 tokenizer metrics (fertility, chars/token, unk rate, round-trip)."""
    enc = tokenizer.encode(text)
    tokens = enc.tokens
    ids = enc.ids
    decoded = tokenizer.decode(ids)
    words = [w for w in text.split() if w]
    unk_id = tokenizer.token_to_id("<|unk|>")
    unk_count = sum(1 for tid in ids if unk_id is not None and tid == unk_id)

    n_tokens = max(1, len(ids))
    fertility = round(len(ids) / max(1, len(words)), 3)
    chars_per_token = round(len(text) / n_tokens, 3)
    unk_rate = round(unk_count / n_tokens, 4)

    norm_in = " ".join(text.split())
    norm_out = " ".join(decoded.split())
    round_trip_exact = decoded == text or norm_out == norm_in

    term_rows = []
    if domain_terms:
        for term in domain_terms:
            t_enc = tokenizer.encode(term)
            term_rows.append({
                "Domain Term": term,
                "Token Count": len(t_enc.tokens),
                "Tokens": " | ".join(t_enc.tokens),
            })

    return {
        "token_count": len(ids),
        "word_count": len(words),
        "char_count": len(text),
        "fertility": fertility,
        "chars_per_token": chars_per_token,
        "unk_rate": unk_rate,
        "round_trip_match": round_trip_exact,
        "tokens": tokens,
        "decoded": decoded,
        "term_fragmentation": term_rows,
    }


def verify_causal_mask_live(model: DecoderOnlyTransformer, device: torch.device) -> Dict[str, Any]:
    """Run the Section 10.3 causal mask test live on the loaded model."""
    model.eval()
    seq_len = min(16, model.max_seq_len)
    base_ids = torch.randint(0, min(100, model.vocab_size), (1, seq_len), device=device)
    perturbed_ids = base_ids.clone()
    perturbed_ids[0, -1] = (perturbed_ids[0, -1] + 7) % min(100, model.vocab_size)

    with torch.no_grad():
        logits_a, _ = model(base_ids)
        logits_b, _ = model(perturbed_ids)

    earlier_diff = (logits_a[:, :-1, :] - logits_b[:, :-1, :]).abs().max().item()
    last_diff = (logits_a[:, -1, :] - logits_b[:, -1, :]).abs().max().item()
    return {
        "passed": earlier_diff < 1e-5,
        "max_earlier_logit_diff": earlier_diff,
        "last_position_logit_diff": last_diff,
        "sequence_length_tested": seq_len,
    }


def verify_checkpoint_integrity(ckpt_path: str, meta_path: str) -> Dict[str, Any]:
    """Check SHA-256 hash of a checkpoint file against its JSON metadata card."""
    actual_sha = compute_sha256(ckpt_path) if os.path.exists(ckpt_path) else "MISSING"
    meta = load_json_file(meta_path, default={}) or {}
    recorded_sha = meta.get("sha256_hash", "N/A")
    return {
        "checkpoint": ckpt_path,
        "exists": os.path.exists(ckpt_path),
        "actual_sha256": actual_sha,
        "recorded_sha256": recorded_sha,
        "hash_matches": actual_sha == recorded_sha,
        "metadata": meta,
    }


def adhoc_chunk_and_search(
    doc_text: str,
    query: str,
    chunk_size_words: int = 80,
    overlap_words: int = 15,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Chunk an ad-hoc faculty document, filter suspicious prompt injections, and rank chunks."""
    words = doc_text.split()
    if not words:
        return {"chunks": [], "blocked_chunks": []}

    step = max(1, chunk_size_words - overlap_words)
    raw_chunks: List[Dict[str, Any]] = []
    for i in range(0, len(words), step):
        segment = " ".join(words[i : i + chunk_size_words])
        raw_chunks.append({"chunk_id": f"adhoc_chunk_{len(raw_chunks)+1}", "text": segment})
        if i + chunk_size_words >= len(words):
            break

    safe_chunks: List[Dict[str, Any]] = []
    blocked_chunks: List[Dict[str, Any]] = []
    for ch in raw_chunks:
        is_safe, reason = check_prompt_safety(ch["text"])
        if is_safe:
            safe_chunks.append(ch)
        else:
            blocked_chunks.append({**ch, "reason": reason})

    if not safe_chunks:
        return {"chunks": [], "blocked_chunks": blocked_chunks}

    vec = DomainVectorizer()
    vec.fit([c["text"] for c in safe_chunks])
    q_vec = vec.transform(query)
    scored = []
    for ch in safe_chunks:
        c_vec = vec.transform(ch["text"])
        sim = vec.compute_similarity(q_vec, c_vec)
        scored.append({
            "chunk_id": ch["chunk_id"],
            "source_title": "Ad-Hoc Supplied Document",
            "citation": f"[Ad-Hoc Document, {ch['chunk_id']}]",
            "text": ch["text"],
            "score": round(sim, 4),
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    reranker = LexicalReranker()
    reranked = reranker.rerank(query, scored[: max(top_k, 5)], top_n=top_k)
    return {"chunks": reranked, "blocked_chunks": blocked_chunks}


def bootstrap_confidence_interval(
    values: List[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute sample mean, standard deviation, and 95% bootstrap confidence interval."""
    if not values:
        return {"n": 0, "mean": 0.0, "std": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    n = len(values)
    mean_val = sum(values) / n
    var_val = sum((v - mean_val) ** 2 for v in values) / max(1, n - 1)
    std_val = var_val ** 0.5

    rng = random.Random(seed)
    boot_means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    ci_low = boot_means[int(0.025 * n_boot)]
    ci_high = boot_means[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "n": n,
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
    }


def run_pytest_suite() -> Tuple[int, str]:
    """Execute the full repository pytest suite and return exit code and combined output."""
    env = dict(os.environ)
    env["PYTHONPATH"] = "."
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/unit/", "tests/integration/", "tests/safety/", "-v"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    output = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
    return proc.returncode, output.strip()
