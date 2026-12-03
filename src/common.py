"""Paths, export helpers, deterministic project configuration."""
from pathlib import Path
import json

import pandas as pd
import yaml

RAW = Path("data/raw/github_original")
TABLES = Path("outputs/tables")
FIGURES = Path("outputs/figures")
MODELS = Path("outputs/models")
LOGS = Path("outputs/logs")
OUT = Path("outputs/reports")
INTERIM = Path("data/interim")
DATA = Path("data/processed")
FEATURES = Path("data/features")
CONFIG = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
SEED = CONFIG["seed"]


def save(name, df):
    df.to_csv(TABLES / f"{name}.csv", index=False, encoding="utf-8-sig")
    return df


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def parquet(folder, name, df):
    df.to_parquet(folder / f"{name}.parquet", index=False)
    return df


def frame(folder, name):
    return pd.read_parquet(folder / f"{name}.parquet")


def note(name, data):
    (LOGS / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str),
                                      encoding="utf-8")
