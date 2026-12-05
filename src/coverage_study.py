"""Compare equal-sized assistant portfolios on identical questions."""
from itertools import combinations
import math

import numpy as np
import pandas as pd

from src.data import DERIVED, SEED, save
from src.homogeneity import bundles, resample_ci


def compare(answers, links, unit, scenario, rng):
    sources = bundles(links, unit)
    platforms = sorted(answers.platform.unique())
    curve, options, details, marginal = [], [], [], []
    for qid, group in answers.groupby("query_id"):
        by_platform = {r.platform: sources.get(r.answer_id, set()) for r in group.itertuples()}
        for cohort, portfolio in (
            ("same_all_platforms", platforms if set(by_platform) == set(platforms)
             and all(by_platform.values()) else []),
            ("same_all_captured", platforms if set(by_platform) == set(platforms) else []),
            ("available_nonempty", sorted(p for p, domains in by_platform.items() if domains)),
        ):
            if len(portfolio) < 2:
                continue
            family, topic = group.family.iloc[0], group.topic.iloc[0]
            previous = 0
            for k in range(1, len(portfolio) + 1):
                counts, duplication, zero, start_gains = [], [], [], []
                for choice in combinations(portfolio, k):
                    union = set().union(*(by_platform[p] for p in choice))
                    n = len(union)
                    raw = sum(len(by_platform[p]) for p in choice)
                    counts.append(n)
                    duplication.append((raw - n) / raw if raw else np.nan)
                    if cohort != "available_nonempty":
                        options.append((cohort, qid, family, k, "+".join(choice), n))
                    if k > 1:
                        for last in choice:
                            prior = tuple(p for p in choice if p != last)
                            new = n - len(set().union(*(by_platform[p] for p in prior)))
                            zero.append(new == 0)
                            start_gains.append(new)
                            if cohort == "same_all_platforms" and k == 2:
                                marginal.append((qid, family, prior[0], last, new))
                avg = np.mean(counts)
                gain = avg - previous
                if k > 1:
                    assert np.isclose(gain, np.mean(start_gains))
                details.append((cohort, qid, family, topic, len(portfolio), k, avg, gain,
                                np.mean(zero) if zero else 0., np.nanmean(duplication) if any(counts) else np.nan))
                previous = avg
    cols = ["cohort","query_id","family","topic","available","assistants","union","added","zero_added","duplicate_share"]
    frame = pd.DataFrame(details, columns=cols)
    # The available cohort is stratified by the exact number of participating platforms.
    for key, g in frame.groupby(["cohort","available","assistants"]):
        lo, hi = resample_ci(g["union"], g.family, rng)
        alo, ahi = resample_ci(g.added, g.family, rng)
        curve.append((*key, len(g), g.family.nunique(), g["union"].mean(), lo, hi,
                      g.added.mean(), alo, ahi, g.zero_added.mean(), g.duplicate_share.mean()))
    curve = pd.DataFrame(curve, columns=["cohort","available","assistants","queries","families","mean_union","lo","hi",
                                        "mean_added","added_lo","added_hi","zero_added","duplicate_share"])
    combos = pd.DataFrame(options, columns=["cohort","query_id","family","assistants","combination","union"])
    ranks = combos.groupby(["cohort","assistants","combination"])["union"].agg(["size","mean","median"]).reset_index()
    direction = pd.DataFrame(marginal, columns=["query_id","family","first","added_platform","gain"])
    direction_rows = []
    for (first, second), g in direction.groupby(["first","added_platform"]):
        lo, hi = resample_ci(g.gain, g.family, rng)
        direction_rows.append((first, second, len(g), g.gain.mean(), lo, hi, g.gain.eq(0).mean()))
    columns = ["first","added_platform","queries","mean_added","lo","hi","zero_added"]
    return (curve.assign(scenario=scenario), ranks.assign(scenario=scenario),
            pd.DataFrame(direction_rows, columns=columns).assign(scenario=scenario),
            frame.assign(scenario=scenario))


def analyze():
    answers = pd.read_parquet(DERIVED / "answers.parquet")
    citations = pd.read_parquet(DERIVED / "links.parquet")
    marked = citations.query("marked").dropna(subset=["registered_domain"])
    supported = answers.loc[answers.platform.isin(marked.platform.unique())]
    top = marked.drop_duplicates(["answer_id","registered_domain"]).registered_domain.value_counts().head(10).index
    runs = [
        (supported, marked, "registered_domain", "marked_domain"),
        (supported, marked, "url", "marked_url"),
        (supported, marked.loc[~marked.registered_domain.isin(top)], "registered_domain", "remove_top10"),
        (answers, citations, "registered_domain", "all_captured_links"),
    ]
    results = [compare(*args, np.random.default_rng(SEED+i)) for i, args in enumerate(runs)]
    tables = [pd.concat(parts, ignore_index=True) for parts in zip(*results)]
    for name, frame in zip(("coverage_curve","coverage_combinations","coverage_direction"), tables):
        save(name, frame)
    details = tables[-1]
    details.to_parquet(DERIVED/"coverage_by_question.parquet", index=False)
    primary = details.query("scenario=='marked_domain' and cohort=='same_all_platforms'")
    assert primary.groupby("assistants").query_id.nunique().nunique() == 1
    assert (primary.added >= -1e-10).all()
    save("coverage_by_topic", primary.groupby(["topic","assistants"])[["union","added","duplicate_share"]]
         .agg(["size","mean"]).pipe(lambda x: x.set_axis(["_".join(c) for c in x.columns], axis=1)).reset_index())
    print("Portfolio coverage comparisons:", len(tables[0]), flush=True)
