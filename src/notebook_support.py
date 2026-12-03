"""Inspect saved output or recompute a research notebook stage."""
import importlib
import os
from pathlib import Path
import sys
from IPython.display import Image, display

from src.common import CONFIG, FIGURES, RAW, TABLES, read


def setup():
    print("Python:",sys.executable)
    print("Source:",CONFIG["source"])
    print("Seed:",CONFIG["seed"])
    print("Mode:",os.environ.get("AI_CITATION_MODE","recompute"))
    assert (RAW/"answers.csv").is_file() and (RAW/"citations.csv").is_file()


def step(value):
    module,command=value.split(".")
    if os.environ.get("AI_CITATION_MODE","recompute")=="review":
        print(f"{value}: reading artifacts from the recorded project run")
    elif os.environ.get("AI_CITATION_MODE")=="replay" and value in {"ml_models.analyze","ml_extensions.analyze","torch_extension.analyze"}:
        print(f"{value}: training previously executed in Env1; replay follows")
    else:
        result=getattr(importlib.import_module("src."+module),command)()
        print(value,getattr(result,"shape","completed"))


def table(name):
    path=TABLES/f"{name}.csv"
    if not path.is_file():
        print(f"{path} is produced by this or a later stage. See the dependency order in README.")
        return
    d=read(name)
    print(f"{name}: {len(d):,} rows")
    display(d.head(13))


def chart(name):
    f=FIGURES/f"{name}.png"
    if f.is_file():display(Image(filename=str(f),width=700))
    else:print(f"{f} is produced by this or a later stage.")
