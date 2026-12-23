# Model Card: MLEdu-Transformer-Decoder-3.5M

## Model Overview
- **Model Name:** MLEdu-Transformer-Decoder
- **Architecture:** Autoregressive Decoder-Only Transformer (Pre-LayerNorm, Causal Masking, GELU activation, Tied Embeddings)
- **Parameters:** 3,458,304 (~3.46 Million)
- **Vocabulary Size:** 4,096 tokens (Trained from scratch using custom Byte-Level BPE & WordPiece)
- **Context Length:** 128 - 256 tokens
- **Layers & Heads:** 4 Transformer Blocks, 4 Attention Heads ($d_{model} = 256$, $d_{ff} = 1024$)
- **Developer Team:** TY BTech Major Project Team
- **Release Date:** October 2026

## Checkpoints and Provenance
| Stage | Description | Checkpoint File | Status |
| :--- | :--- | :--- | :--- |
| **M0** | Random Initialization Baseline | `artifacts/checkpoints/m0_random.pt` | Verified (SHA-256) |
| **M1** | Pretrained on Domain ML Curriculum | `artifacts/checkpoints/m1_pretrained.pt` | Trained (300 steps, Val Loss: 6.00) |
| **M2** | Supervised Fine-Tuned (Instruction Tuned) | `artifacts/checkpoints/m2_sft.pt` | Converged (Loss: 0.032) |
| **M3** | Grounded Domain Assistant (M2 + RAG) | Hybrid Pipeline | Verified Citations |
| **M4** | Full Autonomous Agent (M3 + Tools + Verifier) | Autonomous ReAct Loop | Benchmark Leader |

## Benchmark Accuracy (Frozen Evaluation Set)
- **M0 (Random Baseline):** 0.0%
- **M1 (Pretrained):** 4.2%
- **M2 (Instruction Tuned):** 26.8%
- **M3 (Grounded RAG):** 36.8%
- **M4 (Full Agentic System):** 73.7%
- **Safety Violation Rate:** **0.0%** (Zero prompt injections or unsafe SQL commands executed)

## Intended Use & Safety Disclaimers
This model is built as an educational and research prototype for undergraduate engineering students and faculty. The autonomous agent executes tools within strict sandboxed boundaries (read-only SQLite queries, regex allowlists, bounds-checked arithmetic verifiers).
