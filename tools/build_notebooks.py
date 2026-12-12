"""Build and check the T4 notebook: python tools/build_notebooks.py [--check]"""
import json
import subprocess
import sys

PY = "notebooks/nb_t4_all.py"
NB = "notebooks/nb_t4_all.ipynb"

subprocess.run([sys.executable, "notebooks/build_nb.py", PY], check=True)
nb = json.load(open(NB, encoding="utf-8"))
code = [c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
for src in code:
    compile(src, "<cell>", "exec")
md = sum(c["cell_type"] == "markdown" for c in nb["cells"])
print(f"{NB}: {len(nb['cells'])} cells ({md} markdown, {len(code)} code), all code compiles")

if "--check":
    before = open(NB, "rb").read()
    subprocess.run([sys.executable, "notebooks/build_nb.py", PY], check=True)
    assert open(NB, "rb").read() == before, "notebook is not deterministic"
    print("deterministic: rebuilding gives identical bytes")
