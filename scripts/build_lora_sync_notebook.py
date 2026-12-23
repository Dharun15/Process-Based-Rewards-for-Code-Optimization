"""Write notebooks/lora_sync_test.ipynb: the LoRA sync test for a free Google Colab GPU.

The repository is private, so the notebook carries the three files it needs instead of
cloning. Run this again after changing one of them:

    python -m scripts.build_lora_sync_notebook
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["src/config.py", "src/engine.py", "scripts/lora_sync_test.py"]
# Same versions as the December training logs, so the test covers the setup that collapsed.
# unsloth_zoo and torchao are pinned too: their newest releases need a newer torch than 2.8.0.
INSTALL = """%%capture
!pip install uv
!uv pip install --system "unsloth==2025.11.6" "unsloth_zoo==2025.11.6" "torchao==0.13.0" \\
    "vllm==0.10.2" "transformers==4.56.2" bitsandbytes"""


def cell(kind, text):
    extra = {"outputs": [], "execution_count": None} if kind == "code" else {}
    return {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True), **extra}


def main():
    cells = [
        cell("markdown", "# LoRA sync test\n\nChecks whether the text generator uses the weights being trained.\n\n"
                         "1. Runtime > Change runtime type > T4 GPU\n2. Run the install cell, then Runtime > Restart session\n"
                         "3. Run the remaining cells. The last one prints five result lines."),
        cell("code", INSTALL),
        cell("code", "!mkdir -p src scripts\n!nvidia-smi --query-gpu=name,memory.total --format=csv"),
        *(cell("code", f"%%writefile {name}\n" + (ROOT / name).read_text()) for name in FILES),
        cell("code", "!python -m scripts.lora_sync_test --backend project --out lora_sync.json 2>&1 "
                     "| tee lora_sync.log | grep -E 'phrase|Error|error'"),
        cell("code", "from google.colab import files\nfiles.download('lora_sync.json')\nfiles.download('lora_sync.log')"),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 0, "cells": cells,
                "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
    (ROOT / "notebooks/lora_sync_test.ipynb").write_text(json.dumps(notebook, indent=1))


if __name__ == "__main__":
    main()
