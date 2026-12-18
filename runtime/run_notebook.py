"""Run the notebook headless (no Jupyter server needed).

Usage:  python run_notebook.py tabfm_label_noise.ipynb executed.ipynb
The executed copy is written even if a cell fails, so the error can be read there.
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

src, dst = sys.argv[1], sys.argv[2]
nb = nbformat.read(src, as_version=4)
client = NotebookClient(nb, timeout=None, kernel_name="python3",
                        resources={"metadata": {"path": str(Path(src).resolve().parent)}})
try:
    client.execute()
finally:
    nbformat.write(nb, dst)
