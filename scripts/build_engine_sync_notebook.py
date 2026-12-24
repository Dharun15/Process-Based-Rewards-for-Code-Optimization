"""Write notebooks/engine_sync_test.ipynb: scripts/engine_sync_test.py for a free Google Colab GPU.

The repository is private, so the notebook carries the files it needs instead of cloning.
(notebooks/lora_sync_test.ipynb is the earlier test, kept as it was run on the old engine.) Run this again after changing one of them:

    python -m scripts.build_engine_sync_notebook
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["src/config.py", "src/engine.py", "scripts/engine_sync_test.py"]
# Same versions as the December training logs, so the test covers the setup that collapsed.
# unsloth_zoo and torchao are pinned too: their newest releases need a newer torch than 2.8.0.
INSTALL = """%%capture
!pip install uv
!uv pip install --system "unsloth==2025.11.6" "unsloth_zoo==2025.11.6" "torchao==0.13.0" \\
    "vllm==0.10.2" "transformers==4.56.2" bitsandbytes"""

# vLLM 0.10.2 cannot compile the model on a T4: Unsloth's default asks for full CUDA graphs, which
# the attention code used on that GPU does not support. Turning compilation off changes the speed,
# not which weights are used. Only the notebook's copy of engine.py gets this.
T4_FIX = ("fast_inference=True", "fast_inference=True, enforce_eager=True, compilation_config=0")

RUN = """!rm -f engine_sync.json
!python -m scripts.engine_sync_test --out engine_sync.json > engine_sync.log 2>&1
!grep -E "^(PASS|FAIL|all engine)" engine_sync.log
if "all engine checks passed" not in open("engine_sync.log").read():
    print("\\nThe test did not finish. End of the log:\\n")
    !tail -n 60 engine_sync.log"""

DOWNLOAD = """import os
from google.colab import files
for name in ("engine_sync.json", "engine_sync.log"):
    if os.path.exists(name):
        files.download(name)"""


def notebook_copy(name):
    code = (ROOT / name).read_text()
    if name == "src/engine.py":
        assert code.count(T4_FIX[0]) == 1
        code = code.replace(*T4_FIX)
    return f"%%writefile {name}\n{code}"


def cell(kind, text):
    extra = {"outputs": [], "execution_count": None} if kind == "code" else {}
    return {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True), **extra}


def main():
    cells = [
        cell("markdown", "# Engine sync test\n\nChecks that rollouts from the repaired engine use the weights being trained.\n\n"
                         "1. Runtime > Change runtime type > T4 GPU\n2. Run the install cell, then Runtime > Restart session\n"
                         "3. Run the remaining cells. The test takes a few minutes and prints 15 lines that start with PASS."),
        cell("code", INSTALL),
        cell("code", "!mkdir -p src scripts\n!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        *(cell("code", notebook_copy(name)) for name in FILES),
        cell("code", RUN),
        cell("code", DOWNLOAD),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 0, "cells": cells,
                "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
    (ROOT / "notebooks/engine_sync_test.ipynb").write_text(json.dumps(notebook, indent=1))


if __name__ == "__main__":
    main()
