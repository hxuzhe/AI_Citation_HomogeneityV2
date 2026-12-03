"""Grouped feature ablations and out-of-domain experiments."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate
from threadpoolctl import threadpool_limits

from src.common import CONFIG, FEATURES, SEED, frame, save
from src.ml_models import pipe
from src.model_evaluation import regression


def load_split():
    x=frame(FEATURES,"ml_dataset")
    s=frame(FEATURES,"ml_split")
    assert x[["query_id","query_family","pair"]].equals(s[["query_id","query_family","pair"]])
    tr=np.flatnonzero(s.partition.eq("train"))
    te=np.flatnonzero(s.partition.eq("test"))
    folds=[(np.flatnonzero(s.cv_fold.iloc[tr].ne(k)),np.flatnonzero(s.cv_fold.iloc[tr].eq(k))) for k in range(1,CONFIG["folds"]+1)]
    return x,tr,te,folds


@threadpool_limits.wrap(limits=3)
def analyze():
    x,tr,te,folds=load_split()
    y=x.jaccard
    specs={"basic":"basic","topic":"topic","TFIDF":"tfidf","pair_only":"pair",
           "query_plus_pair":"basic+pair","query_nlp_pair":"basic+tfidf+topic+pair",
           "all_available":"basic+tfidf+topic+pair+sbert"}
    if any(k.startswith("sbert_") for k in x):
        specs["SBERT"]="sbert"
    rows=[]
    for name,spec in specs.items():
        est=pipe(x,Ridge(alpha=10),spec)
        cv=cross_validate(est,x.iloc[tr],y.iloc[tr],cv=folds,scoring="neg_root_mean_squared_error",error_score="raise")
        fit=est.fit(x.iloc[tr],y.iloc[tr])
        rows.append({"specification":name,"actual_feature_spec":spec,"cv_rmse":-cv["test_score"].mean(),
                     **regression(y.iloc[te],fit.predict(x.iloc[te]))})
    save("feature_ablation",pd.DataFrame(rows))
    rows=[]
    def score(name,source,target,tr_idx,te_idx,spec):
        if len(tr_idx)<25 or len(te_idx)<20:
            return
        assert set(x.query_family.iloc[tr_idx]).isdisjoint(x.query_family.iloc[te_idx])
        p=pipe(x,Ridge(alpha=10),spec).fit(x.iloc[tr_idx],y.iloc[tr_idx]).predict(x.iloc[te_idx])
        rows.append(dict(experiment=name,train_scope=source,test_scope=target,
                         train_rows=len(tr_idx),test_rows=len(te_idx),test_queries=x.query_id.iloc[te_idx].nunique(),
                         train_families=x.query_family.iloc[tr_idx].nunique(),test_families=x.query_family.iloc[te_idx].nunique(),
                         unseen_pairs=" | ".join(sorted(set(x.pair.iloc[te_idx])-set(x.pair.iloc[tr_idx]))),
                         **regression(y.iloc[te_idx],p)))
    pairs=sorted(x.pair.unique())
    # Fit once per source pair for the directed pair-transfer matrix.
    for pair in pairs:
        left=tr[x.pair.iloc[tr].eq(pair)]
        spec="basic+tfidf"
        start=pipe(x,Ridge(alpha=10),spec).fit(x.iloc[left],y.iloc[left])
        assert set(x.query_family.iloc[left]).isdisjoint(x.query_family.iloc[te])
        for other in pairs:
            if pair==other:continue
            right=te[x.pair.iloc[te].eq(other)]
            prediction=start.predict(x.iloc[right])
            rows.append(dict(experiment="pair_to_pair",train_scope=pair,test_scope=other,
                             train_rows=len(left),test_rows=len(right),test_queries=x.query_id.iloc[right].nunique(),
                             train_families=x.query_family.iloc[left].nunique(),test_families=x.query_family.iloc[right].nunique(),
                             unseen_pairs=other,**regression(y.iloc[right],prediction)))
    for e in sorted(set(x.assistant_a)|set(x.assistant_b)):
        exposed=(x.assistant_a.eq(e)|x.assistant_b.eq(e)).to_numpy()
        score("leave_one_platform_out","pairs without "+e,e,tr[~exposed[tr]],te[exposed[te]],"basic+tfidf")
    for t in sorted(x.topic.unique()):
        in_topic=x.topic.eq(t).to_numpy()
        score("leave_one_topic_out","other topics",str(t),tr[~in_topic[tr]],te[in_topic[te]],"basic+tfidf+pair")
    save("transfer_evaluation",pd.DataFrame(rows))
    spec="basic+tfidf+pair"
    trials=[]
    for seed,ratio,k in [(SEED,.22,5),(SEED+1,.22,5),(SEED+2,.22,5),
                         (SEED,.30,5),(SEED,.15,5),(SEED,.22,3),(SEED,.22,8)]:
        left,right=next(GroupShuffleSplit(n_splits=1,test_size=ratio,random_state=seed).split(x,y,x.query_family))
        assert set(x.query_id.iloc[left]).isdisjoint(x.query_id.iloc[right])
        cv=GroupKFold(k)
        est=pipe(x,Ridge(alpha=10),spec)
        cvres=cross_validate(est,x.iloc[left],y.iloc[left],groups=x.query_family.iloc[left],cv=cv,
                             scoring="neg_root_mean_squared_error",error_score="raise")
        best=est.fit(x.iloc[left],y.iloc[left])
        trials.append(dict(seed=seed,test_share_families=ratio,folds=k,train_rows=len(left),test_rows=len(right),
                           cv_rmse=-cvres["test_score"].mean(),**regression(y.iloc[right],best.predict(x.iloc[right]))))
    return save("regression_design_sensitivity",pd.DataFrame(trials))
