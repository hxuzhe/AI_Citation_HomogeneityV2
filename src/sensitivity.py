"""Verify the main finding on alternative source definitions and prediction subsets."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data import DERIVED,SEED,save
from src.homogeneity import bundles,holm,pair_data


def analyze():
    c=pd.read_parquet(DERIVED/"links.parquet").query("marked").dropna(subset=["registered_domain"])
    a=pd.read_parquet(DERIVED/"answers.parquet")
    a=a.loc[a.platform.isin(c.platform.unique())]
    counts=c.groupby("query_id").platform.nunique()
    matched=counts[counts.eq(a.platform.nunique())].index
    top=c.drop_duplicates(["answer_id","registered_domain"]).registered_domain.value_counts().head(10).index
    scenarios=[
        ("all_platforms_have_sources",a[a.query_id.isin(matched)],c,"registered_domain"),
        ("remove_top_ten",a,c[~c.registered_domain.isin(top)],"registered_domain"),
        ("canonical_url",a,c,"url"),
    ]
    rows=[]
    for index,(name,a0,c0,unit) in enumerate(scenarios):
        _,r,_,_=pair_data(a0,bundles(c0,unit),name,unit,np.random.default_rng(SEED+index+1),True)
        r=r.query("null=='topic_exact_size'").copy()
        r["p_holm"]=holm(r.p_two_sided)
        rows.append(r.assign(scenario=name))
    results=save("null_sensitivity",pd.concat(rows,ignore_index=True))
    p=pd.read_parquet(DERIVED/"selection_predictions.parquet")
    cand=pd.read_parquet(DERIVED/"candidate_selection.parquet").query("partition=='test'")[["query_id","platform","domain","family"]]
    p=p.merge(cand,on=["query_id","platform","domain"],validate="many_to_one")
    group_size=p.groupby(["model","query_id","platform"]).label.transform("size")
    many=p[group_size.gt(5)].copy()
    r=[]
    for model,g in many.groupby("model"):
        counts=g.groupby(["query_id","platform"]).label.sum()
        ranked=g.sort_values(["query_id","platform","score","domain"],ascending=[True,True,False,True])
        hits=ranked.groupby(["query_id","platform"]).head(5).groupby(["query_id","platform"]).label.sum()
        valid=counts.gt(0)
        hits=hits.reindex(counts.index,fill_value=0)
        r.append((model,len(g),int(valid.sum()),g.label.mean(),average_precision_score(g.label,g.score),
                  hits[valid].gt(0).mean(),(hits[valid]/counts[valid]).mean()))
    save("ranking_larger_pools",pd.DataFrame(r,columns=["model","candidates","rank_groups","positive_rate","ap","hit_at_5","recall_at_5"]))
    print("Null robustness comparisons:",len(results),flush=True)


if __name__=="__main__":
    analyze()
