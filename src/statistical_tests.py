"""Matched comparisons and predeclared sensitivity analyses."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from threadpoolctl import threadpool_limits

from src.common import CONFIG, DATA, FEATURES, INTERIM, SEED, frame, parquet, save
from src.concentration_metrics import calculate, weighted_counts
from src.similarity_metrics import build_pairs, compare, get_sources, pair_summary


def cluster_mean(g,y,rng):
    summary=g.groupby("query_family")[y].agg(["sum","count"])
    total,n=summary.to_numpy().T
    res=np.empty(CONFIG["bootstrap_draws"])
    for lo in range(0,len(res),50):
        k=min(50,len(res)-lo)
        d=rng.integers(0,len(summary),(k,len(summary)))
        res[lo:lo+k]=total[d].sum(axis=1)/n[d].sum(axis=1)
    return np.quantile(res,[.025,.975])


def bootstrap_hhi(a,c,rng):
    d=c.dropna(subset=["source_domain"]).drop_duplicates(["answer_id","source_domain"]).merge(a[["answer_id","query_family"]],on="answer_id")
    families=sorted(a.query_family.unique()); ids={v:i for i,v in enumerate(families)}
    reps=CONFIG["bootstrap_draws"]
    rows=[]
    for engine,g in d.groupby("platform"):
        domains=pd.factorize(g.source_domain)[0]
        x=csr_matrix((np.ones(len(g)),(g.query_family.map(ids),domains)),shape=(len(families),domains.max()+1))
        values=np.zeros(reps)
        for start in range(0,reps,25):
            m=min(25,reps-start)
            frequencies=rng.multinomial(len(families),np.full(len(families),1/len(families)),size=m)
            totals=np.asarray(x.T @ frequencies.T).T
            values[start:start+m]=(totals**2).sum(axis=1)/(totals.sum(axis=1)**2)
        t=np.asarray(x.sum(axis=0)).ravel()
        lo,hi=np.quantile(values,[.025,.975])
        rows.append((engine,len(families),(t/t.sum())@(t/t.sum()),lo,hi,reps))
    return save("concentration_bootstrap",pd.DataFrame(rows,columns=["platform","families","hhi","ci_low","ci_high","draws"]))


def concentration_tests(a,c,rng):
    z=calculate(c,["answer_id"],grain="citation_occurrence").merge(a[["answer_id","platform","query_id","query_family"]],on="answer_id")
    family=z.groupby(["query_family","platform"]).hhi.mean().reset_index()
    ens=sorted(family.platform.unique())
    rows=[]
    stat,p=kruskal(*(family.loc[family.platform.eq(e),"hhi"] for e in ens))
    rows.append(dict(test="Kruskal-Wallis (descriptive, overlapping groups)",platform_a="all",platform_b="all",statistic=stat,p=p))
    ordered=z.pivot(index=["query_family","query_id"],columns="platform",values="hhi")
    for e,f in combinations(ens,2):
        u=family.loc[family.platform.eq(e),"hhi"]; v=family.loc[family.platform.eq(f),"hhi"]
        test=mannwhitneyu(u,v)
        rows.append(dict(test="Mann-Whitney (descriptive, overlapping groups)",platform_a=e,platform_b=f,
                         statistic=test.statistic,p=test.pvalue,effect=2*test.statistic/(len(u)*len(v))-1))
        gaps=ordered[e].sub(ordered[f]).dropna().rename("gap").reset_index()
        if len(gaps)<6: continue
        block=gaps.groupby("query_family").gap.agg(["sum","count"]); denominator=block["count"].sum()
        effect=block["sum"].sum()/denominator
        stats=[]
        for _ in range(CONFIG["permutation_draws"]):
            stats.append((rng.choice([-1,1],len(block))*block["sum"]).sum()/denominator)
        p=(1+np.sum(np.abs(stats)>=abs(effect)-1e-14))/(len(stats)+1)
        lo,hi=cluster_mean(gaps,"gap",rng)
        rows.append(dict(test="matched query, family sign-permutation",platform_a=e,platform_b=f,statistic=effect,
                         p=p,effect=effect,ci_low=lo,ci_high=hi,n=len(gaps),families=len(block)))
    out=pd.DataFrame(rows)
    out["p_holm"]=np.nan
    for _,ix in out.groupby("test").groups.items():
        out.loc[ix,"p_holm"]=multipletests(out.loc[ix,"p"],method="holm")[1]
    return save("concentration_pair_tests",out)


def overlap_tests(main,a,c,rng):
    sources=get_sources(c,weights="binary")
    rows=[]
    for (e,f),g in main.groupby(["assistant_a","assistant_b"]):
        g=g.dropna(subset=["jaccard"])
        lo,hi=cluster_mean(g,"jaccard",rng)
        # Pivot the baseline on the same paired set where both platforms have marked domains.
        h=g.loc[g.domains_a.gt(0)&g.domains_b.gt(0)]
        left=[set(sources[i]) for i in h.answer_a]
        right=[set(sources[i]) for i in h.answer_b]
        obs=h.jaccard.mean()
        perm=[]
        if len(h)>=6:
            for _ in range(CONFIG["permutation_draws"]):
                j=rng.permutation(len(h))
                perm.append(np.mean([len(d & right[k])/len(d | right[k]) for d,k in zip(left,j)]))
        rows.append(dict(assistant_a=e,assistant_b=f,valid_pairs=len(g),families=g.query_family.nunique(),estimate=g.jaccard.mean(),
                         ci_low=lo,ci_high=hi,both_citing_pairs=len(h),matched_both_citing_jaccard=obs,
                         mismatched_mean=np.mean(perm) if perm else np.nan,
                         matched_minus_mismatched=obs-np.mean(perm) if perm else np.nan,
                         p=(np.sum(np.asarray(perm)>=obs-1e-14)+1)/(len(perm)+1) if perm else np.nan))
    out=pd.DataFrame(rows)
    out["p_holm"]=multipletests(out.p.fillna(1),method="holm")[1]
    save("pair_similarity_inference",out)
    # Compare platform combinations on the exact set of matched queries for those two combinations.
    w=main.dropna(subset=["jaccard"]).assign(pair=lambda t:t.assistant_a+" + "+t.assistant_b)
    w=w.pivot(index=["query_family","query_id"],columns="pair",values="jaccard")
    comparisons=[]
    for e,f in combinations(w.columns,2):
        g=w[e].sub(w[f]).dropna().rename("delta").reset_index()
        if len(g)<15:continue
        b=g.groupby("query_family").delta.sum().to_numpy()
        effect=g.delta.mean()
        random=(rng.integers(0,2,(CONFIG["permutation_draws"],len(b)),dtype=np.int8)*2-1)@b/len(g)
        lo,hi=cluster_mean(g,"delta",rng)
        comparisons.append((e,f,len(g),len(b),effect,lo,hi,(1+(np.abs(random)>=abs(effect)-1e-14).sum())/(len(random)+1)))
    tests=pd.DataFrame(comparisons,columns=["pair_a","pair_b","matched_queries","families","mean_diff","ci_low","ci_high","p"])
    tests["p_holm"]=multipletests(tests.p,method="holm")[1]
    return save("pair_difference_tests",tests)


def topic_results(main,a,c,rng):
    q=frame(FEATURES,"query_features")[["query_id","topic"]]
    sim=main.merge(q,on="query_id",validate="many_to_one")
    totals=sim.groupby(["topic","assistant_a","assistant_b"]).jaccard.agg(["size","count","mean","median"]).reset_index()
    save("topic_pair_similarity",totals)
    save("topic_concentration",calculate(c.merge(q,on="query_id",validate="many_to_one"),["platform","topic"]))
    topic_size=q.groupby("topic").size().rename("queries").reset_index()
    save("topic_sizes",topic_size)
    d=sim.dropna(subset=["jaccard"]).groupby(["query_family","query_id","topic"]).jaccard.mean().reset_index()
    flags=d.groupby("query_family").topic.nunique()
    d=d.loc[d.query_family.isin(flags[flags.eq(1)].index)].groupby(["query_family","topic"]).jaccard.mean().reset_index()
    groups=[arr.jaccard.to_numpy() for _,arr in d.groupby("topic") if len(arr)>5]
    if len(groups)>1:
        s,p=kruskal(*groups)
        save("topic_overlap_test",pd.DataFrame([dict(statistic=s,p=p,topics=len(groups),families=sum(map(len,groups)))]))
    return totals


def robustness(a,c,main):
    eligible=sorted(main.assistant_a.unique().tolist()+[v for v in main.assistant_b.unique() if v not in set(main.assistant_a)])
    aa=a.loc[a.platform.isin(eligible)]
    j=aa.groupby("query_id").platform.nunique()
    all_sets=get_sources(c,weights="binary")
    tables=[]; concentration=[]
    d=c.loc[c.flagged]
    ranked=d.dropna(subset=["source_domain"]).drop_duplicates(["answer_id","source_domain"]).source_domain.value_counts().rename("frequency").reset_index().sort_values(["frequency","source_domain"],ascending=[False,True])
    k=len(eligible)
    shared=d.groupby("source_domain").platform.nunique()
    cases=[
        ("main_registered",aa,d,"domain","answer_unique"),("all_captured_six",a,c,"domain","answer_unique"),
        ("raw_citation_weights",aa,d,"domain","citation_occurrence"),("unique_URL",aa,d,"url","answer_unique"),("host",aa,d,"host","answer_unique"),
        ("at_least_two_platforms",aa.loc[aa.query_id.isin(j[j.ge(2)].index)],d,"domain","answer_unique"),
        ("all_five_matched",aa.loc[aa.query_id.isin(j[j.eq(k)].index)],d,"domain","answer_unique"),
        ("all_six_observed",a.loc[a.query_id.isin(a.groupby("query_id").platform.nunique().loc[lambda s:s.eq(6)].index)],c,"domain","answer_unique"),
        ("two_domains_per_answer",aa.loc[aa.flagged_domains.ge(2)],d,"domain","answer_unique"),
        ("drop_longest_one_percent",aa.loc[aa.answer_word_count.le(aa.answer_word_count.quantile(.99))],d,"domain","answer_unique"),
        ("one_query_per_family",aa.loc[aa.query_id.isin(aa.groupby("query_family").query_id.min())],d,"domain","answer_unique"),
        ("drop_top_common_domains",aa,d.loc[~d.source_domain.isin(shared[shared.eq(k)].index)],"domain","answer_unique")]
    for rank in (1,5,10):
        cases.append((f"drop_top_{rank}",aa,d.loc[~d.source_domain.isin(ranked.head(rank).source_domain)],"domain","answer_unique"))
    for name, ans, src, unit,grain in cases:
        weights=get_sources(src,unit,weights="binary" if grain=="answer_unique" else "occurrence")
        t=build_pairs(ans,weights)
        tables.append(pair_summary(t,name).assign(queries=t.query_id.nunique(),answers=len(ans)))
        hit=src.loc[src.answer_id.isin(ans.answer_id)]
        concentration.append(calculate(hit,["platform"],{"domain":"source_domain","url":"url","host":"source_host"}[unit],grain)
                             .assign(scenario=name,answers=len(ans),queries=ans.query_id.nunique()))
    only=main.loc[main.domains_a.gt(0)&main.domains_b.gt(0)]
    tables.append(pair_summary(only,"both_platforms_marked_sources").assign(queries=only.query_id.nunique()))
    tables.append(pair_summary(main.fillna({"jaccard":0}),"both_empty_as_zero").assign(queries=main.query_id.nunique()))
    t=pd.concat(tables,ignore_index=True)
    t["rank"]=t.groupby("scenario").mean_jaccard.rank(ascending=False,method="min")
    base=t.loc[t.scenario.eq("main_registered"),["assistant_a","assistant_b","mean_jaccard","rank"]].rename(columns={"mean_jaccard":"baseline_mean","rank":"baseline_rank"})
    t=t.merge(base,on=["assistant_a","assistant_b"],how="left",validate="many_to_one")
    t["mean_difference"]=t.mean_jaccard-t.baseline_mean
    save("similarity_robustness",t)
    table=pd.concat(concentration,ignore_index=True)
    table["hhi_rank"]=table.groupby("scenario").hhi.rank(ascending=False,method="min")
    base_h=table.loc[table.scenario.eq("main_registered")].set_index("platform").hhi
    table["hhi_difference"]=table.hhi-table.platform.map(base_h)
    save("concentration_robustness",table)
    return t


@threadpool_limits.wrap(limits=3)
def analyze():
    rng=np.random.default_rng(SEED)
    a=frame(DATA,"answer_panel")
    raw=frame(INTERIM,"cleaned_citations")
    c=raw.loc[raw.flagged&raw.valid_domain]
    main=frame(DATA,"query_pair_similarity")
    bootstrap_hhi(a,c,rng)
    concentration_tests(a,c,rng)
    overlap_tests(main,a,c,rng)
    topic_results(main,a,c,rng)
    return robustness(a,raw,main)
