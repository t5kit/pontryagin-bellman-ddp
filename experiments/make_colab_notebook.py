"""Write a self-contained Colab notebook that runs the PDDP part of `table2.py` on a GPU.

    python experiments/make_colab_notebook.py

The package, the script and the config are embedded, so the notebook needs no repository access.
"""

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "colab" / "table2_pddp.ipynb"
FILES = [
    *sorted((ROOT / "src").rglob("*.py")),
    ROOT / "experiments" / "table2.py",
    ROOT / "configs" / "table2.json",
    ROOT / "LICENSE",
]

SETUP = '''# 1. Unpack the code and check the GPU
import base64, io, os, subprocess, sys, tarfile
from pathlib import Path

BASE = Path("/content") if Path("/content").exists() else Path.cwd()
CODE = BASE / "pddp_code"
CODE.mkdir(exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(ARCHIVE))) as tar:
    tar.extractall(CODE)
ENV = {**os.environ, "PYTHONPATH": str(CODE / "src")}

def run(*args):
    """Run Python in the code folder and show its output as it comes."""
    p = subprocess.Popen([sys.executable, "-u", *map(str, args)], cwd=CODE, env=ENV, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in p.stdout:
        print(line, end="")
    if p.wait():
        raise RuntimeError("the command failed, see the output above")

run("-c", "import jax; print('jax', jax.__version__, jax.devices())")'''

STORAGE = """# 2. Results folder. Google Drive survives a disconnect, the Colab disk does not
USE_DRIVE = True
OUT = BASE / "table2"
if USE_DRIVE and Path("/content").exists():
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/pddp_table2")
print(OUT)"""

SPEED = '''# 3. Speed test: a few iterations, and an upper bound of the total time
run("-c", """
import json, sys, time
sys.path.insert(0, "experiments")
import table2 as T
from pontryagin_bellman_ddp.pddp import Options
cfg = json.load(open("configs/table2.json"))
problem, g = T.make_problem(cfg["cases"]["5rev"], 10), T.guesses(cfg, "5rev", 10)[:125] * 0.05
T.solve_batch(problem, g, Options(max_iter=5), chunk=5)
t = time.time()
T.solve_batch(problem, g, Options(max_iter=20), chunk=5)
s = (time.time() - t) / 20
print(f"{s:.2f} s per iteration of 125 samples")
print(f"all 14 runs: at most about {s * 800 * 4 * 14 / 3600:.1f} h")
""")'''

RUN = """# 4. The study. If the session ends, run all cells again: finished batches are skipped
RUNS = {"1rev": (5, 10), "2rev": (5, 10), "5rev": (5, 10, 15)}
for case, stages in ((c, n) for c, ns in RUNS.items() for n in ns):
    for setting in ("paper", "scaled"):
        run("experiments/table2.py", "pddp", case, stages, setting, "--out", OUT, *EXTRA)"""

SUMMARY = """# 5. Summary, and one zip file to download
import shutil
run("experiments/table2.py", "summary", "--out", OUT)
archive = shutil.make_archive(str(BASE / "table2_pddp_results"), "zip", OUT)
if Path("/content").exists():
    from google.colab import files
    files.download(archive)"""


def main():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for f in FILES:
            info = tarfile.TarInfo(str(f.relative_to(ROOT)))  # no owner or path of this machine
            data = f.read_bytes()
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    archive = base64.b64encode(buffer.getvalue()).decode()
    intro = (
        "# Convergence study (Table 2), PDDP part\n\n"
        "Choose **Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**. "
        "Cell 2 asks for access to Google Drive; set `USE_DRIVE = False` to do without."
    )
    codes = [
        f'ARCHIVE = "{archive}"\nEXTRA = []  # e.g. ["--samples", 10] for a quick look\n\n{SETUP}',
        STORAGE,
        SPEED,
        RUN,
        SUMMARY,
    ]
    cells = [{"cell_type": "markdown", "id": "intro", "metadata": {}, "source": intro}]
    for i, code in enumerate(codes, 1):
        cells.append(
            {
                "cell_type": "code",
                "id": f"cell{i}",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": code,
            }
        )
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1))
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
