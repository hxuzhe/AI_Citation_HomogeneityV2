"""Recompute the study from the pinned inputs in this checkout."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parent


def setup_runtime():
    os.chdir(ROOT)
    local = ROOT / ".runtime"
    local.mkdir(exist_ok=True)
    for name,folder in (("HF_HOME","huggingface"),("MPLCONFIGDIR","matplotlib"),("NUMBA_CACHE_DIR","numba"),
                        ("JUPYTER_PATH","jupyter"),("JUPYTER_RUNTIME_DIR","jupyter_runtime"),("IPYTHONDIR","ipython"),
                        ("TEMP","tmp"),("TMP","tmp")):
        p=local/folder
        p.mkdir(exist_ok=True)
        os.environ[name]=str(p)
    for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
        os.environ[name]="3"
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    os.environ["PYTHONIOENCODING"]="utf-8"
    candidates=[str(p) for p in (ROOT/".project_packages",ROOT/".semantic_packages") if p.is_dir()]
    if candidates:
        sys.path[:0]=candidates
        os.environ["PYTHONPATH"]=os.pathsep.join(candidates+[os.environ.get("PYTHONPATH","")])


def main():
    setup_runtime()
    from src import report, verification
    if "--finalize" not in sys.argv[1:]:
        from src import (coverage_study, data, homogeneity, learning, overlap_learning, panels,
                         sensitivity, source_structure, text_clusters)
        data.analyze()
        homogeneity.analyze()
        learning.analyze()
        sensitivity.analyze()
        coverage_study.analyze()
        source_structure.analyze()
        panels.analyze()
        text_clusters.text()
        text_clusters.portfolios()
        overlap_learning.analyze()
    report.render()
    verification.analyze()
    from src.notebooks import execute
    execute()


if __name__=="__main__":
    main()
