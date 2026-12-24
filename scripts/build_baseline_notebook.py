"""Write notebooks/baseline.ipynb: scripts/baseline.py for a free Google Colab GPU.

The repository is private, so the notebook carries the code and the TSVC tasks as a zip file.
SimdBench is left out. Run this again after changing any of the code:

    python -m scripts.build_baseline_notebook
"""
import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path

from scripts.build_engine_sync_notebook import INSTALL, T4_FIX, cell

ROOT = Path(__file__).resolve().parent.parent
DATA = "data/processed/simd-all-fixed-avx.jsonl"
FILES = ["scripts/baseline.py", "data/splits/tsvc.json", "src/config.py", "src/engine.py", "src/splits.py",
         "src/train_util.py", "src/verifier.py", "src/correctness.py", "src/speedup.py", "src/utils.hpp"]

GENERATE = """!python -m scripts.baseline generate --out baseline > generate.log 2>&1
!grep -E "^(loaded|round)" generate.log
import os
if not os.path.exists("baseline/answers.jsonl"):
    print("\\nNo answers were written. End of the log:\\n")
    !tail -n 60 generate.log"""

DOWNLOAD = """from google.colab import files
!zip -qr baseline.zip baseline generate.log
files.download("baseline.zip")"""


def payload() -> bytes:
    contents = {name: (ROOT / name).read_bytes() for name in FILES}
    for folder, pattern in (("src/verification", "*.py"), ("src/tests/known_good", "tsvc_*.cpp")):
        for path in sorted((ROOT / folder).glob(pattern)):
            contents[f"{folder}/{path.name}"] = path.read_bytes()
    tasks = (ROOT / DATA).read_text(encoding="utf-8").splitlines(keepends=True)
    contents[DATA] = "".join(t for t in tasks if json.loads(t)["dataset"] == "tsvc").encode()
    engine = contents["src/engine.py"].decode()
    assert engine.count(T4_FIX[0]) == 1
    contents["src/engine.py"] = engine.replace(*T4_FIX).encode()

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(zipfile.ZipInfo(name), data.replace(b"\r\n", b"\n"), zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def main():
    encoded = "\n".join(textwrap.wrap(base64.b64encode(payload()).decode(), 120))
    unpack = ("import base64, io, zipfile\n"
              f'CODE = """\n{encoded}\n"""\n'
              'zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(".")\n'
              "!nvidia-smi --query-gpu=name,memory.total --format=csv")
    cells = [
        cell("markdown", "# First-try baseline\n\nThe untrained 1.5B model answers each of the 147 TSVC kernels 8 times.\n\n"
                         "1. Runtime > Change runtime type > T4 GPU\n2. Run the install cell, then Runtime > Restart session\n"
                         "3. Run the remaining cells in order. The last one downloads `baseline.zip`."),
        cell("code", INSTALL),
        cell("code", unpack),
        cell("code", GENERATE),
        cell("code", "!python -m scripts.baseline score --out baseline"),
        cell("code", DOWNLOAD),
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 0, "cells": cells,
                "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
    (ROOT / "notebooks/baseline.ipynb").write_bytes(json.dumps(notebook, indent=1).encode())


if __name__ == "__main__":
    main()
