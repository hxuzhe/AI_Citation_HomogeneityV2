"""Validate response identities and standardize captured URLs, preserving provenance."""
import re
import unicodedata
from functools import lru_cache
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import pandas as pd

from src.common import DATA, INTERIM, parquet, save
from src.data_loader import KEY, load

TRACKING = {"gclid", "fbclid", "msclkid", "ved", "mc_cid", "mc_eid"}
PREFIX = re.compile(
    r"^(?:top \d+ |what (?:are|is|causes) |how (?:to|do i) |most common |"
    r"warning signs of |side effects of |symptoms of |causes of |benefits of |"
    r"advantages of |disadvantages of |pros and cons of |step by step guide to |"
    r"best |worst |common mistakes (?:in|when) |beginner(?:'s|s)? guide to |"
    r"tips for |complete guide to |everything you need to know about |importance of |"
    r"how much does |what happens if |difference between )", re.I)
SUFFIX = re.compile(r"\s+(?:in 20\d{2}|for beginners|step by step|explained|examples?)$")


def normalize_text(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def family(value):
    text = normalize_text(value).strip(" ?.!")
    for _ in range(3):
        text = SUFFIX.sub("", PREFIX.sub("", text)).strip()
    key = re.sub(r"[^\w]+", " ", text).strip()
    return key if len(key) > 2 else normalize_text(value)


def clean():
    import tldextract
    extractor = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=())
    @lru_cache(maxsize=200000)
    def parse(address):
        if not isinstance(address, str) or not address.strip():
            return None, None, None
        try:
            parts = urlsplit(address.strip())
            host = parts.hostname
            if parts.scheme not in {"http", "https"} or not host or "." not in host or any(c.isspace() for c in host):
                return None, None, None
            host = host.encode("idna").decode("ascii").lower().rstrip(".")
            domain = extractor(host).top_domain_under_public_suffix or None
            filtered = [(k,v) for k,v in parse_qsl(parts.query, keep_blank_values=True)
                        if not (k.lower().startswith("utm_") or k.lower() in TRACKING)]
            netloc = host
            if parts.port and (parts.scheme, parts.port) not in {("http", 80), ("https", 443)}:
                netloc += f":{parts.port}"
            address = urlunsplit((parts.scheme, netloc, parts.path or "/", urlencode(sorted(filtered)), ""))
            return address, host, domain
        except (ValueError, UnicodeError):
            return None, None, None

    answers = load("answers")
    citations = load("citations")
    if answers.duplicated(KEY).any():
        raise ValueError("Answer composite key must be unique")
    answers = answers.sort_values(["query", "platform", "snapshot_id"]).reset_index(drop=True)
    answers["answer_id"] = np.arange(1, len(answers) + 1)
    answers["query_id"] = pd.factorize(answers["query"], sort=True)[0] + 1
    answers["query_norm"] = answers["query"].map(normalize_text)
    answers["query_family"] = answers["query"].map(family)
    answers["timestamp"] = pd.to_datetime(answers.timestamp, format="mixed", utc=True, errors="raise")
    source = citations.merge(answers[KEY + ["answer_id", "query_id"]], on=KEY, how="left", validate="many_to_one")
    if source.answer_id.isna().any():
        raise ValueError("Unmatched citation rows")
    source["timestamp"] = pd.to_datetime(source.timestamp, format="mixed", utc=True, errors="coerce")
    parsed = pd.DataFrame(source.citation_url_clean.map(parse).tolist(), columns=["url", "source_host", "source_domain"], index=source.index)
    source = pd.concat([source, parsed], axis=1)
    source["flagged"] = source.cited_flag.eq(True)
    source["valid_domain"] = source.source_domain.notna()
    source["valid_url"] = source.url.notna()
    source["citation_id"] = np.arange(1, len(source) + 1)
    assert source.groupby("answer_id").size().reindex(answers.answer_id, fill_value=0).to_numpy().tolist() == answers.citation_count.to_list()
    for flag, subset in (("all", source), ("flagged", source.loc[source.flagged])):
        answers[f"{flag}_rows"] = answers.answer_id.map(subset.groupby("answer_id").size()).fillna(0).astype(int)
        answers[f"{flag}_domains"] = answers.answer_id.map(subset.groupby("answer_id").source_domain.nunique()).fillna(0).astype(int)
    mapping = source[["domain", "source_host", "source_domain", "valid_domain"]].drop_duplicates().sort_values(["domain", "source_host"])
    mapping.to_csv(INTERIM / "domain_mapping.csv", index=False, encoding="utf-8-sig")
    parquet(INTERIM, "cleaned_answers", answers)
    parquet(INTERIM, "cleaned_citations", source)
    parquet(DATA, "answer_panel", answers)
    url = source.loc[source.valid_url].sort_values(["answer_id", "citation_index"]).drop_duplicates(["answer_id", "url"])
    parquet(DATA, "citation_panel", url)
    invalid = source.loc[~source.valid_domain, ["answer_id", "platform", "domain", "citation_url_raw", "citation_url_clean", "valid_url"]]
    save("invalid_domain_rows", invalid)
    save("cleaning_summary", pd.DataFrame([{
        "answers": len(answers), "queries": answers.query_id.nunique(), "families": answers.query_family.nunique(),
        "source_rows": len(source), "valid_urls": source.valid_url.sum(), "valid_domain_rows": source.valid_domain.sum(),
        "unique_answer_url": len(url), "answer_domain_incidence": source.loc[source.valid_domain].drop_duplicates(["answer_id", "source_domain"]).shape[0],
        "flagged_rows": source.flagged.sum(), "zero_captured_answers": answers.all_rows.eq(0).sum(),
        "zero_flagged_answers": answers.flagged_rows.eq(0).sum(),
    }]))
    return answers
