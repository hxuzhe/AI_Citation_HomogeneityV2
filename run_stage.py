"""Run a named pipeline function under Env1 using project-local caches."""
from pathlib import Path
import importlib
import os
import sys

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
for name, path in {
    "IPYTHONDIR":"ipython","JUPYTER_RUNTIME_DIR":"jupyter_runtime","JUPYTER_CONFIG_DIR":"jupyter_config",
    "JUPYTER_DATA_DIR":"jupyter_data","JUPYTER_PATH":"jupyter_data","MPLCONFIGDIR":"matplotlib",
    "NUMBA_CACHE_DIR":"numba","TMP":"tmp","TEMP":"tmp","HF_HOME":"huggingface","NLTK_DATA":"nltk",
}.items():
    target=ROOT/".runtime"/path
    target.mkdir(exist_ok=True,parents=True)
    os.environ[name]=str(target)
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["PYTHONIOENCODING"]="utf-8"
os.environ["HF_HUB_DISABLE_TELEMETRY"]="1"
os.environ["LOKY_MAX_CPU_COUNT"]="3"
os.environ["OMP_NUM_THREADS"]="3"
os.environ["OPENBLAS_NUM_THREADS"]="3"
local=[str(ROOT/p) for p in (".semantic_packages",".project_packages")]
os.environ["PYTHONPATH"]=os.pathsep.join([*local,os.environ.get("PYTHONPATH","")])
sys.path[:0]=local

if __name__=="__main__":
    for step in sys.argv[1:]:
        module,func=step.split(".")
        print(step, flush=True)
        result=getattr(importlib.import_module("src."+module),func)()
        print(getattr(result,"shape",result), flush=True)
