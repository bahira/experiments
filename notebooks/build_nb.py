"""Convert a jupytext-style .py (cells separated by '# %%') into .ipynb.

Usage: python build_nb.py notebooks/nb_*.py
Each '# %%' starts a cell; '# %% [markdown]' makes it a markdown cell.
"""
import glob
import json
import re
import sys

paths = sys.argv[1:] or glob.glob("nb_*.py")
for path in paths:
    cells = []
    text = open(path, encoding="utf-8").read()
    for chunk in re.split(r"^# %%.*$", text, flags=re.M)[1:]:
        chunk = chunk.strip("\n")
        if not chunk.strip():
            continue
        if chunk.lstrip().startswith("[markdown]"):
            src = "\n".join(chunk.split("\n")[1:]).strip("\n")
            cells.append({"cell_type": "markdown", "metadata": {}, "source": src})
        else:
            cells.append({"cell_type": "code", "execution_count": None,
                          "metadata": {}, "outputs": [], "source": chunk})
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                      "name": "python3"},
                       "language_info": {"name": "python", "version": "3"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = path[:-3] + ".ipynb"
    json.dump(nb, open(out, "w", encoding="utf-8"), indent=1)
    print(f"wrote {out}: {len(cells)} cells")
