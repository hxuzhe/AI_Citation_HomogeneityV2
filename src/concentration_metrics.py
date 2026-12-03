"""Platform, answer and topic source concentration with consistent denominators."""
import numpy as np
import pandas as pd

from src.common import DATA, FEATURES, INTERIM, frame, parquet, save


def metrics(x):
    v = np.sort(np.asarray(x, dtype=float))
    v = v[v > 0]
    n = len(v)
    keys = ("hhi", "normal_hhi", "shannon", "normal_entropy", "effective_sources", "gini",
            "top5", "top10", "top20", "top50")
    if not n:
        return {"source_count": 0, "events": 0, **dict.fromkeys(keys, np.nan)}
    s = v/v.sum()
    hhi = float(s@s)
    entropy = float(-s @ np.log(s))
    return {"source_count": n, "events": int(v.sum()), "hhi": hhi,
            "normal_hhi": (hhi-1/n)/(1-1/n) if n>1 else np.nan, "shannon": entropy,
            "normal_entropy": entropy/np.log(n) if n>1 else np.nan, "effective_sources": np.exp(entropy),
            "gini": float((2*np.arange(1,n+1) @ s-(n+1))/n), **{f"top{k}": s[-k:].sum() for k in [5,10,20,50]}}


def weighted_counts(c, group, unit="source_domain", grain="answer_unique"):
    c = c.dropna(subset=[unit])
    keys = list(dict.fromkeys(group + ["answer_id", unit]))
    if grain == "answer_unique":
        c = c.drop_duplicates(keys)
    return c.groupby(group + [unit], sort=True).size().rename("frequency").reset_index()


def calculate(c, group, unit="source_domain", grain="answer_unique"):
    counts = weighted_counts(c, group, unit, grain)
    return pd.DataFrame([{**dict(zip(group, k if isinstance(k, tuple) else (k,))), **metrics(g.frequency)}
                         for k,g in counts.groupby(group, sort=True)])


def analyze():
    a = frame(DATA, "answer_panel")
    c = frame(INTERIM, "cleaned_citations")
    main = c.loc[c.flagged]
    tables = []
    for cohort, d in (("marked", main), ("all", c)):
        for unit, grain in (("source_domain", "answer_unique"), ("url", "answer_unique"),
                            ("source_domain", "citation_occurrence"), ("source_host", "answer_unique")):
            tables.append(calculate(d, ["platform"], unit, grain).assign(scope=cohort, unit=unit, grain=grain))
    total = save("platform_concentration", pd.concat(tables, ignore_index=True))
    joined = []
    for scope, d in (("marked", main), ("all", c)):
        for grain in ("answer_unique", "citation_occurrence"):
            tab = calculate(d, ["answer_id"], "source_domain", grain)
            answer = a[["answer_id", "query_id", "query_family", "platform"]].merge(tab, on="answer_id", how="left")
            answer[["source_count","events"]] = answer[["source_count","events"]].fillna(0)
            joined.append(answer.assign(scope=scope, grain=grain))
    answer = parquet(DATA, "answer_concentration", pd.concat(joined, ignore_index=True))
    save("query_platform_concentration", answer.loc[answer.scope.eq("marked") & answer.grain.eq("answer_unique")])
    counts = weighted_counts(main, ["platform"])
    counts["share"] = counts.frequency.div(counts.groupby("platform").frequency.transform("sum"))
    save("platform_domain_ranking", counts.sort_values(["platform", "frequency", "source_domain"], ascending=[True,False,True]))
    lorenz = []
    for engine, group in counts.groupby("platform"):
        f = np.sort(group.frequency.to_numpy())
        lorenz.append(pd.DataFrame({"platform":engine,"domain_fraction": np.arange(len(f)+1)/len(f),
                                    "citation_fraction": np.r_[0,np.cumsum(f)/f.sum()]}))
    save("lorenz_points", pd.concat(lorenz))
    return total
