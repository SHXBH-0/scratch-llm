with open("scripts/build_transformer_colab.py") as f:
    content = f.read()

# Fix 1: model.eval() and torch.no_grad() for causal mask test
old_causal = """logits_a, _ = model(seq_a)
logits_b, _ = model(seq_b)
diff = torch.max(torch.abs(logits_a[0, :10, :] - logits_b[0, :10, :])).item()
assert diff < 1e-5, f"Causal mask leakage detected! Max difference: {diff}" """

# Let's replace the causal test block
causal_target = """# 2. Causal Mask Invariance (Future Token Leakage Test)
# Changing token at index 10 MUST NOT alter logits at position 5
seq_a = torch.randint(0, VOCAB_SIZE, (1, 16), device=device)
seq_b = seq_a.clone()
seq_b[0, 10] = (seq_b[0, 10] + 1) % VOCAB_SIZE # alter future token

logits_a, _ = model(seq_a)
logits_b, _ = model(seq_b)
diff = torch.max(torch.abs(logits_a[0, :10, :] - logits_b[0, :10, :])).item()
assert diff < 1e-5, f"Causal mask leakage detected! Max difference: {diff}"
print(f"   [2/6] Causal Mask Leakage Test: PASSED (Max early difference = {diff:.2e})")"""

causal_replacement = """# 2. Causal Mask Invariance (Future Token Leakage Test)
# Changing future tokens MUST NOT alter logits of preceding positions
model.eval()
seq_a = torch.randint(0, VOCAB_SIZE, (1, 16), device=device)
seq_b = seq_a.clone()
seq_b[0, 10:] = torch.randint(0, VOCAB_SIZE, (6,), device=device) # alter future tokens

with torch.no_grad():
    logits_a, _ = model(seq_a)
    logits_b, _ = model(seq_b)

diff = torch.max(torch.abs(logits_a[0, :10, :] - logits_b[0, :10, :])).item()
assert diff < 1e-5, f"Causal mask leakage detected! Max difference: {diff}"
print(f"   [2/6] Causal Mask Leakage Test: PASSED (Max early difference = {diff:.2e})")
model.train()"""

assert causal_target in content, "Target not found in content"
content = content.replace(causal_target, causal_replacement)

# Fix 2: round trip decode match
old_roundtrip = """decoded = tokenizer.decode(encoded.ids)"""
new_roundtrip = """decoded = tokenizer.decode(encoded.ids)
match = decoded.strip().lower() == test_sentence.strip().lower()"""
content = content.replace(old_roundtrip, new_roundtrip)
content = content.replace("test_sentence.lower().strip() == decoded.lower().strip()", "match")

with open("scripts/build_transformer_colab.py", "w") as f:
    f.write(content)

print("Patched successfully")
