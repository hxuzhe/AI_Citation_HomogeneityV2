"""Audit the original author release before any normalization."""
from datetime import datetime, timezone
import hashlib

import pandas as pd

from src.common import LOGS, RAW, save

ORIG = {"answers.csv": "data/parsed/answers.csv", "citations.csv": "data/parsed/citations.csv",
        "queries.csv": "queries/queries.csv", "serp.csv": "data/parsed/serp.csv",
        "source_pages.csv": "data/parsed/source_pages.csv", "README.md": "README.md", "LICENSE": "LICENSE",
        "collector.py": "scripts/01_collect_ai_mode.py", "original_analysis.py": "scripts/05_analyze_patterns.py"}
KEY = ["snapshot_id", "platform", "query", "country"]
BASE = "https://raw.githubusercontent.com/danishashko/ai-citation-patterns/main/"


def load(name):
    return pd.read_csv(RAW / (name + ".csv"), low_memory=False)


def audit():
    manifest, fields, files = [], [], []
    for filename, source in ORIG.items():
        p = RAW / filename
        if not p.exists():
            manifest.append(dict(filename=filename, url=BASE + source, status="missing"))
            continue
        manifest.append(dict(filename=filename, url=BASE + source, status="saved", bytes=p.stat().st_size,
                             sha256=hashlib.file_digest(p.open("rb"), "sha256").hexdigest(),
                             retrieved_utc=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()))
        if p.suffix != ".csv":
            continue
        d = load(p.stem)
        files.append((filename, len(d), len(d.columns), d.isna().sum().sum(), d.duplicated().sum()))
        d.head(10).to_csv(LOGS / f"preview_{p.stem}.csv", index=False, encoding="utf-8-sig")
        for column in d:
            values = d[column]
            date_min = date_max = None
            if "timestamp" in column:
                z = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
                date_min, date_max = str(z.min()), str(z.max())
            fields.append((filename, column, str(values.dtype), values.isna().sum(),
                           values.isna().mean(), values.nunique(), date_min, date_max))
    pd.DataFrame(manifest).to_csv("data/raw/source_manifest.csv", index=False)
    ans, cit, query = [load(x) for x in ("answers", "citations", "queries")]
    reconciled = cit.groupby(KEY, dropna=False).size().rename("rows").reset_index()
    joined = ans.merge(reconciled, on=KEY, how="left", validate="one_to_one").fillna({"rows": 0})
    keys = [("answers", "snapshot_id", ans.duplicated("snapshot_id").sum()),
            ("answers", "snapshot_id/platform/query/country", ans.duplicated(KEY).sum()),
            ("answers", "query/platform/country", ans.duplicated(["query", "platform", "country"]).sum()),
            ("citations", "snapshot_id/platform/query/country/citation_index", cit.duplicated(KEY + ["citation_index"]).sum()),
            ("queries", "query", query.duplicated("query").sum())]
    save("audit_keys", pd.DataFrame(keys, columns=["table", "candidate", "duplicate_rows"]))
    extra = [{"check": "citation rows without matching answer", "count": len(cit.merge(ans[KEY], on=KEY, how="left", indicator=True, validate="many_to_one").query("_merge != 'both'"))},
             {"check": "answer rows with declared link count differing from released citation-row count", "count": joined.citation_count.ne(joined.rows).sum()},
             {"check": "answer rows matching auxiliary queries.csv verbatim", "count": ans["query"].isin(query["query"]).sum()},
             {"check": "auxiliary query texts matching actual answer texts verbatim", "count": query["query"].isin(ans["query"]).sum()}]
    save("audit_join_checks", pd.DataFrame(extra))
    grouped = cit.groupby("platform").agg(captured_rows=("cited_flag", "size"),
        cited_true=("cited_flag", lambda x: x.eq(True).sum()), cited_false=("cited_flag", lambda x: x.eq(False).sum()),
        flag_missing=("cited_flag", lambda x: x.isna().sum())).reset_index()
    save("audit_citation_flags", grouped)
    save("audit_fields", pd.DataFrame(fields, columns=["file", "column", "dtype", "missing", "missing_share", "unique", "date_min", "date_max"]))
    return save("audit_files", pd.DataFrame(files, columns=["file", "rows", "columns", "missing_cells", "exact_duplicate_rows"]))
