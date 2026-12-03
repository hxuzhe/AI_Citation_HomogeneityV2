"""Matched-query source sets, observed support and alternative overlap definitions."""
from collections import Counter
from itertools import combinations

import numpy as np
import pandas as pd

from src.common import DATA, INTERIM, frame, parquet, save

UNITS = {"domain": "source_domain", "url": "url", "host": "source_host"}


def get_sources(source, unit="domain", weights="occurrence"):
    column = UNITS[unit]
    counts = (source.loc[source[column].notna() & source[column].ne(""), ["answer_id", column]]
              .value_counts().rename("count").reset_index())
    if weights == "binary":
        counts["count"] = 1
    return {a: dict(zip(group[column], group["count"])) for a, group in counts.groupby("answer_id")}


def compare(x, y):
    a, b = x.keys(), y.keys()
    common = a & b
    union = len(a) + len(b) - len(common)
    cross = sum(x[d] * y[d] for d in common)
    min_sum = sum(min(x[d], y[d]) for d in common)
    max_sum = sum(x.values()) + sum(y.values()) - min_sum
    denom = (sum(v*v for v in x.values()) * sum(v*v for v in y.values())) ** 0.5
    return (len(a), len(b), len(common), union, len(common)/union if union else np.nan,
            cross/denom if denom else np.nan, min_sum/max_sum if max_sum else np.nan,
            len(common)/min(len(a), len(b)) if a and b else np.nan)


def build_pairs(answers, sources):
    records = []
    ordered = answers.sort_values(["query_id", "platform"])
    for qid, rows in ordered.groupby("query_id", sort=True):
        obs = list(rows[["platform", "answer_id", "query_family"]].itertuples(index=False, name=None))
        if len({o[0] for o in obs}) != len(obs):
            raise ValueError("Multiple observed responses per exact query-platform require a run-aware pair design")
        for a, b in combinations(obs, 2):
            records.append((qid, a[2], a[0], b[0], a[1], b[1], *compare(sources.get(a[1], {}), sources.get(b[1], {}))))
    return pd.DataFrame(records, columns=["query_id", "query_family", "assistant_a", "assistant_b", "answer_a", "answer_b",
                                          "domains_a", "domains_b", "common_count", "union_count",
                                          "jaccard", "cosine", "weighted_jaccard", "overlap"])


def pair_summary(pairs, label):
    agg = (pairs.groupby(["assistant_a", "assistant_b"]).agg(
        observed_pairs=("query_id", "size"), valid_pairs=("jaccard", "count"),
        mean_jaccard=("jaccard", "mean"), median_jaccard=("jaccard", "median"),
        mean_cosine=("cosine", "mean"), mean_weighted_jaccard=("weighted_jaccard", "mean"),
        mean_overlap=("overlap", "mean"), shared_domains=("common_count", "sum"), union_domains=("union_count", "sum"))
        .reset_index())
    agg["union_weighted_jaccard"] = agg.shared_domains.div(agg.union_domains.where(agg.union_domains.gt(0)))
    return agg.assign(scenario=label)


def build_candidates(answers, sources):
    records = []
    for query, rows in answers.groupby("query_id"):
        sets = {r.platform: sources.get(r.answer_id, {}) for r in rows.itertuples(index=False)}
        union = set().union(*sets.values())
        for engine, counts in sets.items():
            records.extend((query, engine, d, counts.get(d, 0), int(d in counts)) for d in sorted(union))
    return pd.DataFrame(records, columns=["query_id", "platform", "domain", "citation_count", "cited"])


def analyze():
    a = frame(DATA, "answer_panel")
    c = frame(INTERIM, "cleaned_citations")
    f = c.loc[c.flagged & c.valid_domain]
    eligible = sorted(f.platform.unique())
    main_answers = a.loc[a.platform.isin(eligible)]
    domain = get_sources(f)
    main = build_pairs(main_answers, domain)
    parquet(DATA, "query_pair_similarity", main)
    candidates = build_candidates(main_answers, domain)
    parquet(DATA, "query_assistant_domain_panel", candidates)
    overall = build_pairs(a, get_sources(c))
    parquet(DATA, "query_pair_all_captured_links", overall)
    output = pd.concat([pair_summary(main, "marked_citations"), pair_summary(overall, "all_captured_links")])
    save("pair_similarity_summary", output)
    matrix = {}
    for variable, label in {"mean_jaccard":"mean_jaccard", "median_jaccard":"median_jaccard", "mean_cosine":"mean_cosine",
                            "mean_weighted_jaccard":"mean_weighted_jaccard", "mean_overlap":"mean_overlap", "valid_pairs":"pair_n"}.items():
        part = pair_summary(main, "marked_citations")
        out = pd.DataFrame(np.nan, columns=eligible, index=eligible)
        for r in part.itertuples():
            out.loc[r.assistant_a, r.assistant_b] = out.loc[r.assistant_b, r.assistant_a] = getattr(r, variable)
        save(f"matrix_{label}", out.rename_axis("platform").reset_index())
    pos = candidates.loc[candidates.cited.eq(1)]
    shared = pos.groupby(["query_id", "domain"]).platform.nunique().rename("platforms").reset_index()
    save("query_domain_overlap", shared.platforms.value_counts().sort_index().rename("query_domain_count").reset_index())
    roster = pos.groupby(["domain", "platform"]).size().unstack(fill_value=0)
    coverage = roster.gt(0).sum(axis=1).rename("platforms")
    save("shared_domains", roster.assign(platforms=coverage, answer_domain_count=roster.sum(axis=1))
         .sort_values(["platforms", "answer_domain_count"], ascending=False).reset_index())
    domain_summary = pos.groupby("domain").agg(query_count=("query_id", "nunique"), platform_count=("platform", "nunique"),
                                       citation_count=("citation_count", "sum"), answer_domain_count=("cited", "sum")).reset_index()
    parquet(DATA, "domain_summary", domain_summary)
    return output
