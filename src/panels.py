"""Publish analysis units, observed zeroes, and aligned robustness samples."""
from itertools import combinations
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from scipy.stats import kruskal

from src.data import DERIVED, OUT, RAW, SEED, save
from src.homogeneity import bundles, resample_ci


def analyze():
    a=pd.read_parquet(DERIVED/"answers.parquet")
    c=pd.read_parquet(DERIVED/"links.parquet")
    q=pd.read_parquet(DERIVED/"queries.parquet")
    audited=pd.read_csv(OUT/"field_audit.csv")
    counts=pd.read_csv(OUT/"raw_audit.csv").set_index("file").rows
    audited["missing_rate"]=audited.missing/audited.file.map(counts)
    save("field_audit",audited)
    raw=pd.read_csv(RAW/"citations.csv",usecols=["snapshot_id","platform","query","country","citation_index","citation_url_raw",
                                                 "domain"],low_memory=False)
    answer_keys=["snapshot_id","platform","query","country"]
    raw=raw.merge(a[answer_keys+["answer_id"]],on=answer_keys,validate="many_to_one")
    panel=c.merge(raw[["answer_id","citation_index","citation_url_raw","domain"]],
                  on=["answer_id","citation_index"],validate="one_to_one")
    panel["host"]=panel.url.fillna("").map(lambda s:urlsplit(s).hostname if s else None)
    panel.to_parquet(DERIVED/"citation_events.parquet",index=False)
    panel.dropna(subset=["url"]).drop_duplicates(["answer_id","url"]).to_parquet(DERIVED/"citation_panel.parquet",index=False)
    panel[["citation_url_raw","citation_url_clean","url","host","domain","registered_domain"]].drop_duplicates().to_parquet(
        DERIVED/"domain_mapping.parquet",index=False)
    marked=panel.query("marked").dropna(subset=["registered_domain"])
    ans=a.join(marked.groupby("answer_id").registered_domain.nunique().rename("unique_marked_domains"),on="answer_id")
    ans.unique_marked_domains=ans.unique_marked_domains.fillna(0).astype(int)
    ans.to_parquet(DERIVED/"answer_panel.parquet",index=False)
    incidence=marked.groupby(["query_id","platform","registered_domain"]).size().rename("citation_count").reset_index()
    universe=incidence[["query_id","registered_domain"]].drop_duplicates()
    support=ans.loc[ans.platform.isin(incidence.platform.unique()),["query_id","platform"]]
    panel=support.merge(universe,on="query_id").merge(incidence, how="left",
        on=["query_id","platform","registered_domain"],validate="one_to_one")
    panel.citation_count=panel.citation_count.fillna(0).astype(int)
    panel["cited"]=panel.citation_count.gt(0).astype(int)
    assert panel.cited.sum()==len(incidence) and len(panel)>len(incidence)
    panel.to_parquet(DERIVED/"query_assistant_domain_panel.parquet",index=False)
    save("observed_candidate_support",panel.groupby("platform").cited.agg(["size","sum","mean"]).reset_index())
    pairs=pd.read_parquet(DERIVED/"similarity_metrics_panel.parquet")
    pairs.to_parquet(DERIVED/"query_pair_similarity.parquet",index=False)
    topic_inference(pairs)
    ranking=marked.drop_duplicates(["answer_id","registered_domain"]).groupby(["platform","registered_domain"]).size()
    rank=ranking.rename("answer_events").reset_index().sort_values(["platform","answer_events"],ascending=[True,False])
    rank["rank"]=rank.groupby("platform").answer_events.rank(method="first",ascending=False).astype(int)
    save("platform_domain_rank",rank.query("rank <= 100"))
    # Use the same questions under every removal rule; zero unions are explicitly unavailable.
    answer_ids=ans.set_index("answer_id")
    tests=pd.read_parquet(DERIVED/"pair_overlap.parquet").query("n_a>0 and n_b>0")
    all_counts=marked.drop_duplicates(["answer_id","registered_domain"]).registered_domain.value_counts()
    available=incidence.groupby("registered_domain").platform.nunique()
    common=set(all_counts.loc[all_counts.index.isin(available[available.eq(support.platform.nunique())].index)].head(10).index)
    rng=np.random.default_rng(SEED+11)
    global_max=ans.answer_word_count.quantile(.99)
    first=q.sort_values("query_id").drop_duplicates("normalized").query_id
    specifications=[
        ("primary",marked,"registered_domain",np.ones(len(tests),bool)),
        ("exclude_low_citations",marked,"registered_domain",(tests.n_a>=2)&(tests.n_b>=2)),
        ("exclude_long_answers",marked,"registered_domain",tests.answer_id_a.map(answer_ids.answer_word_count).le(global_max)&
         tests.answer_id_b.map(answer_ids.answer_word_count).le(global_max)),
        ("deduplicate_normalized_questions",marked,"registered_domain",tests.query_id.isin(first)),
        ("exclude_top1",marked.loc[~marked.registered_domain.isin(all_counts.head(1).index)],"registered_domain",np.ones(len(tests),bool)),
        ("exclude_top5",marked.loc[~marked.registered_domain.isin(all_counts.head(5).index)],"registered_domain",np.ones(len(tests),bool)),
        ("exclude_top10",marked.loc[~marked.registered_domain.isin(all_counts.head(10).index)],"registered_domain",np.ones(len(tests),bool)),
        ("exclude_shared_top10",marked.loc[~marked.registered_domain.isin(common)],"registered_domain",np.ones(len(tests),bool)),
        ("canonical_url",marked,"url",np.ones(len(tests),bool)),
    ]
    rows=[]
    for label,links,unit,mask in specifications:
        sets=bundles(links,unit)
        for (p1,p2),g in tests.loc[mask].groupby(["platform_a","platform_b"]):
            estimate=[]
            for r in g.itertuples():
                x,y=sets.get(r.answer_id_a,set()),sets.get(r.answer_id_b,set())
                union=x|y
                estimate.append(len(x&y)/len(union) if union else np.nan)
            lo,hi=resample_ci(estimate,g.family,rng)
            rows.append((label,unit,p1,p2,len(g),int(np.isfinite(estimate).sum()),np.nanmean(estimate),lo,hi))
    save("overlap_robustness_grid",pd.DataFrame(rows,columns=["variant","unit","platform_a","platform_b","eligible",
                                                             "valid","mean_jaccard","lo","hi"]))
    print("Standard analysis panels and aligned robustness complete",flush=True)


def topic_inference(pairs):
    rng=np.random.default_rng(SEED+23)
    keys=["platform_a","platform_b","topic"]
    out=[]
    for (a,b,t),g in pairs.groupby(keys):
        if g.family.nunique()<2: continue
        lo,hi=resample_ci(g.jaccard,g.family,rng)
        out.append((a,b,t,len(g),g.family.nunique(),g.jaccard.mean(),lo,hi))
    save("topic_overlap_intervals",pd.DataFrame(out,columns=[*keys,"queries","families","mean","lo","hi"]))
    pair_means=pairs.groupby(keys[:2]).jaccard.transform("mean")
    family=pairs.assign(residual=pairs.jaccard-pair_means).groupby(["family","topic"]).residual.agg(["mean","size"]).reset_index()
    family=family.sort_values(["family","size","topic"],ascending=[True,False,True]).drop_duplicates("family")
    grouped=[g["mean"].to_numpy() for _,g in family.groupby("topic") if len(g)>=10]
    observed=kruskal(*grouped)
    lengths=np.cumsum([len(g) for g in grouped])[:-1]
    values=np.concatenate(grouped)
    null=[kruskal(*np.split(rng.permutation(values),lengths)).statistic for _ in range(499)]
    save("topic_overlap_omnibus",pd.DataFrame([{"families":len(values),"topics":len(grouped),
         "kruskal_statistic":observed.statistic,"p_family_permutation":(1+np.sum(np.asarray(null)>=observed.statistic))/500}]))
