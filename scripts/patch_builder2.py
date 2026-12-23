with open("scripts/build_transformer_colab.py") as f:
    content = f.read()

# 1. Add decoder
old_tok = "tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)"
new_tok = """tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
from tokenizers import decoders
tokenizer.decoder = decoders.ByteLevel()"""
content = content.replace(old_tok, new_tok)

# 2. Checkpoint test in eval mode
old_ckpt = """# 6. Checkpoint Serialization & Logit Invariance
ckpt_path = "artifacts/checkpoints/test_ckpt.pt"
torch.save(model.state_dict(), ckpt_path)
model_reloaded = DecoderOnlyTransformer(vocab_size=VOCAB_SIZE, max_seq_len=256, d_model=256, n_layers=4, n_heads=4, d_ff=1024).to(device)
model_reloaded.load_state_dict(torch.load(ckpt_path, map_location=device))
logits_reloaded, _ = model_reloaded(dummy_inputs)
ckpt_diff = torch.max(torch.abs(logits - logits_reloaded)).item()
assert ckpt_diff == 0.0, f"Checkpoint restoration mismatch: {ckpt_diff}"
print(f"   [6/6] Checkpoint Restoration Invariance: PASSED (Logit delta = {ckpt_diff})")"""

new_ckpt = """# 6. Checkpoint Serialization & Logit Invariance
ckpt_path = "artifacts/checkpoints/test_ckpt.pt"
torch.save(model.state_dict(), ckpt_path)
model_reloaded = DecoderOnlyTransformer(vocab_size=VOCAB_SIZE, max_seq_len=256, d_model=256, n_layers=4, n_heads=4, d_ff=1024).to(device)
model_reloaded.load_state_dict(torch.load(ckpt_path, map_location=device))
model.eval()
model_reloaded.eval()
with torch.no_grad():
    logits_orig, _ = model(dummy_inputs)
    logits_reloaded, _ = model_reloaded(dummy_inputs)
ckpt_diff = torch.max(torch.abs(logits_orig - logits_reloaded)).item()
assert ckpt_diff < 1e-6, f"Checkpoint restoration mismatch: {ckpt_diff}"
print(f"   [6/6] Checkpoint Restoration Invariance: PASSED (Logit delta = {ckpt_diff})")
model.train()"""

assert old_ckpt in content, "old_ckpt not found"
content = content.replace(old_ckpt, new_ckpt)

with open("scripts/build_transformer_colab.py", "w") as f:
    f.write(content)

print("Patched 2 successfully")
