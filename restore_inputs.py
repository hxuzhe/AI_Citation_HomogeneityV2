"""Restore public input files and verify the recorded SHA-256 digests."""
from argparse import ArgumentParser
import csv
import hashlib
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
MODEL = ROOT / ".runtime" / "models" / "all-MiniLM-L6-v2"
MODEL_SOURCE = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
WEIGHTS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
MODEL_FILES = (
    "config.json", "modules.json", "sentence_bert_config.json",
    "config_sentence_transformers.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.txt", "1_Pooling/config.json", "model.safetensors",
)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(url, destination, expected=None):
    if destination.is_file() and (expected is None or sha256(destination) == expected):
        print(f"Available {destination.name}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(destination.suffix + ".part")
    try:
        request = Request(url, headers={"User-Agent": "AI-Citation-Homogeneity/1.0"})
        with urlopen(request, timeout=120) as response, temp.open("wb") as target:
            shutil.copyfileobj(response, target)
        if expected and sha256(temp) != expected:
            raise ValueError(f"Upstream changed. Expected SHA-256 does not match {destination.name}.")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Restored {destination.name}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-model", action="store_true")
    args = parser.parse_args()
    with (ROOT / "data" / "source_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            download(row["source_url"], RAW / row["filename"], row["sha256"])
    if args.semantic_model:
        for file in MODEL_FILES:
            download(MODEL_SOURCE + file, MODEL / file, WEIGHTS_SHA256 if file.endswith(".safetensors") else None)


if __name__ == "__main__":
    main()
