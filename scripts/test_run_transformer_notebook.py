import json

with open("Domain_Specific_LLM_Transformer_Agentic_Colab.ipynb") as f:
    nb = json.load(f)

print(f"Total cells in notebook: {len(nb['cells'])}")
global_env = {}
for i, cell in enumerate(nb["cells"]):
    if cell["cell_type"] == "code":
        code = "".join(cell["source"])
        print(f"Executing cell {i}...")
        exec(code, global_env)
print("ALL CELLS IN TRANSFORMER NOTEBOOK EXECUTED WITHOUT ERRORS!")
