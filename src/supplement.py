"""Check released auxiliary tables and summarize conditional test performance."""
import pandas as pd
from src.common import DATA, FEATURES, INTERIM, frame, save
from src.data_loader import KEY,load
from src.model_evaluation import regression


def audit():
    a=load("answers"); c=load("citations"); q=load("queries"); search=load("serp"); pages=load("source_pages")
    poskeys=KEY+["citation_index"]
    rows=[]
    for name,left,right,keys in (("citations -> answers",c,a,KEY),("answers -> auxiliary queries",a,q,["query"]),
            ("organic search -> observed query",search,a,["query"]),("source pages -> citation position",pages,c,poskeys)):
        got=left.merge(right[keys].drop_duplicates(keys),on=keys,how="left",indicator=True,validate="many_to_one")
        rows.append((name," / ".join(keys),len(left),int(got._merge.eq("both").sum()),int(got._merge.eq("left_only").sum())))
    save("audit_foreign_keys_all",pd.DataFrame(rows,columns=["relationship","key","rows","matched","unmatched"]))
    x=frame(DATA,"answer_panel")
    c=frame(INTERIM,"cleaned_citations")
    result=[
      ("One question recorded by multiple platforms",int(x.groupby("query_id").platform.nunique().gt(1).sum()),"exact questions"),
      ("Repeated answers for one platform and question",int(x.duplicated(["query_id","platform"]).sum()),"additional answer rows"),
      ("Answer with more than one distinct captured URL",int(c.groupby("answer_id").url.nunique().gt(1).sum()),"answers"),
      ("Different answers can include the same URL",int(c.groupby("url").answer_id.nunique().gt(1).sum()),"canonical URLs"),
      ("Domain can contain several distinct URLs",int(c.groupby("source_domain").url.nunique().gt(1).sum()),"registered domains"),
      ("Observed answer with no captured link",int(x.all_rows.eq(0).sum()),"answers"),
      ("Answer has blank question identifier after matching",int(x.query_id.isna().sum()),"answers"),
      ("Captured URL could not be parsed as an HTTP URL",int(c.valid_url.eq(False).sum()),"rows"),
      ("Captured host has no registered PSL domain",int(c.valid_domain.eq(False).sum()),"rows"),
      ("Multiple captured occurrences of the same URL in one answer",int(c.duplicated(["answer_id","url"]).sum()),"additional rows"),
      ("Answer timestamp available",int(x.timestamp.notna().sum()),"answers"),
      ("Citation position index available",int(c.citation_index.notna().sum()),"links"),
      ("Same question recorded on all six platforms",int(x.groupby("query_id").platform.nunique().eq(6).sum()),"exact questions"),
    ]
    return save("data_feasibility",pd.DataFrame(result,columns=["check","count","unit"]))


def conditional_scores():
    y=frame(FEATURES,"regression_test_predictions")
    labels=frame(FEATURES,"ml_dataset")[["query_id","pair","domains_a","domains_b"]]
    d=y.merge(labels,on=["query_id","pair"],validate="many_to_one")
    variants={
        "all_defined":d,
        "both_platforms_marked_sources":d.loc[d.domains_a.gt(0)&d.domains_b.gt(0)],
        "one_platform_empty":d.loc[d.domains_a.eq(0)|d.domains_b.eq(0)],
        "both_at_least_two_domains":d.loc[d.domains_a.ge(2)&d.domains_b.ge(2)],
    }
    records=[]
    for label,values in variants.items():
        for model,g in values.groupby("model"):
            records.append(dict(model=model,subset=label,rows=len(g),queries=g.query_id.nunique(),
                                observed_mean=g.observed.mean(),**regression(g.observed,g.predicted)))
    return save("regression_conditional_holdout",pd.DataFrame(records))

def benchmark_intervals():
    import numpy as np
    from src.common import CONFIG, SEED
    p=frame(FEATURES,"regression_test_predictions")
    unique=frame(FEATURES,"ml_split").query("partition=='test'")[["query_id","pair","query_family"]]
    p=p.merge(unique,on=["query_id","pair"],validate="many_to_one")
    p["sq_error"]=(p.predicted-p.observed)**2
    w=p.pivot(index=["query_family","query_id","pair"],columns="model",values="sq_error")
    group=w.groupby(level="query_family")
    sums=group.sum(); counts=group.size().to_numpy()
    rng=np.random.default_rng(SEED)
    draws=np.concatenate([rng.integers(0,len(sums),(min(50,CONFIG["bootstrap_draws"]-i),len(sums)))
                          for i in range(0,CONFIG["bootstrap_draws"],50)])
    tab=[]; baseline=np.sqrt(sums.Dummy.to_numpy()[draws].sum(axis=1)/counts[draws].sum(axis=1))
    for name in sums:
        err=np.sqrt(sums[name].to_numpy()[draws].sum(axis=1)/counts[draws].sum(axis=1))
        lo,hi=np.quantile(baseline-err,[.025,.975])
        tab.append(dict(model=name,test_rmse_gain_vs_mean=np.sqrt(w.Dummy.mean())-np.sqrt(w[name].mean()),
                        ci_low=lo,ci_high=hi,families=len(sums)))
    return save("regression_benchmark_ci",pd.DataFrame(tab))

def replay_predictions():
    """Reload fitted pipelines and reproduce the frozen test predictions."""
    from pathlib import Path
    import joblib
    import numpy as np
    from scipy.special import expit
    from src.common import MODELS, read
    from src.ml_extensions import load_split
    x,_,te,_=load_split()
    test=x.iloc[te]
    results=[]
    for task,filename,col in (("regression","regression_test_predictions","predicted"),
                               ("classification","classification_test_predictions","score")):
        old=frame(FEATURES,filename)
        for name,vals in old.groupby("model"):
            est=joblib.load(MODELS/f"{task}_{name}.joblib")
            if task=="regression":
                p=est.predict(test)
            elif hasattr(est,"predict_proba"):
                p=est.predict_proba(test)[:,1]
            else:
                p=expit(est.decision_function(test))
            comp=test[["query_id","pair"]].assign(replayed=p).merge(vals[["query_id","pair",col]],
                          on=["query_id","pair"],how="inner",validate="one_to_one")
            assert len(comp)==len(test)
            diff=(comp.replayed-comp[col]).abs().max()
            assert diff<1e-7,(name,diff)
            results.append((task,name,len(comp),diff))
    return save("model_prediction_replay",pd.DataFrame(results,columns=["task","model","test_pairs","max_abs_diff"]))
