"""Predict citation selection on candidates obtained from other platforms."""
from collections import defaultdict
from pathlib import Path
import json
import os
import re
import warnings

import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from scipy.special import expit
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from src.data import DERIVED, SEED, save

LOG = Path("outputs/logs")
MODELS = Path("outputs/models")
TOP_K=5


def select_candidates(a,c):
    citations=c.drop_duplicates(["answer_id","registered_domain"])
    users=defaultdict(set)
    for ans,domain in citations[["answer_id","registered_domain"]].itertuples(index=False,name=None):
        users[ans].add(domain)
    labels=[]; coverage=[]
    for qid, part in a.groupby("query_id"):
        maps={r.platform:users[r.answer_id] for r in part.itertuples()}
        by_domain=defaultdict(set)
        for site,domains in maps.items():
            for domain in domains:by_domain[domain].add(site)
        for r in part.itertuples():
            target=maps[r.platform]
            # Remove the target platform before forming the candidate set.
            other={domain:holders-{r.platform} for domain,holders in by_domain.items() if holders-{r.platform}}
            coverage.append((qid,r.family,r.platform,len(other),len(target),len(set(other)&target)))
            for domain,donors in sorted(other.items()):
                labels.append((qid,r.family,r.platform,domain," ".join(sorted(donors)),int(domain in target)))
    x=pd.DataFrame(labels,columns=["query_id","family","platform","domain","donors","label"])
    coverage=pd.DataFrame(coverage,columns=["query_id","family","platform","candidate_count","actual_marked_domains","recoverable_domains"])
    return x,coverage


def fixed_embeddings(q):
    model_dir=Path(".runtime/models/all-MiniLM-L6-v2")
    if not (model_dir/"model.safetensors").is_file():return None,"weights not available"
    try:
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(3)
        model=SentenceTransformer(str(model_dir),device="cpu",local_files_only=True)
        return model.encode(q.sort_values("query_id").normalized.tolist(),batch_size=96,
                            normalize_embeddings=True,show_progress_bar=False),"executed"
    except (ImportError,OSError,RuntimeError,ValueError) as error:
        return None,str(error)


class Features:
    def __init__(self,queries,history,embedding):
        self.queries=queries.set_index("query_id")
        self.history=history
        self.embedding=embedding

    def fit(self,x):
        q=self.queries.loc[sorted(x.query_id.unique()),"normalized"]
        self.vector=TfidfVectorizer(stop_words="english",ngram_range=(1,2),min_df=2,max_features=14000).fit(q)
        self.reduce=TruncatedSVD(20,n_iter=4,random_state=SEED).fit(self.vector.transform(q))
        if self.embedding is not None:
            self.semantic=TruncatedSVD(16,n_iter=4,random_state=SEED).fit(self.embedding[q.index])
        self.platform=OneHotEncoder(handle_unknown="ignore",sparse_output=False).fit(x[["platform"]])
        h=self.history.loc[self.history.family.isin(x.family)]
        self.global_counts=h.domain.value_counts()
        self.platform_counts=h.groupby(["platform","domain"]).size()
        self.family_counts=h.groupby(["family","domain"]).size()
        self.family_platform=h.groupby(["family","platform","domain"]).size()
        return self

    @staticmethod
    def get(s,x,columns):
        if len(columns)==1:return x[columns[0]].map(s).fillna(0).to_numpy()
        return s.reindex(pd.MultiIndex.from_frame(x[columns]),fill_value=0).to_numpy()

    def numeric(self,x,in_train=False):
        global_n=self.get(self.global_counts,x,["domain"])
        plat_n=self.get(self.platform_counts,x,["platform","domain"])
        if in_train:
            global_n=global_n-self.get(self.family_counts,x,["family","domain"])
            plat_n=plat_n-self.get(self.family_platform,x,["family","platform","domain"])
        assert (global_n>=0).all() and (plat_n>=0).all()
        donor_n=x.donors.str.split().str.len().to_numpy()
        texts=self.queries.normalized.reindex(x.query_id).tolist()
        lengths=np.asarray([(len(t),len(t.split())) for t in texts])
        lexical=np.asarray([len(set(re.findall(r"\w+",domain))&set(re.findall(r"\w+",t)))
                            for domain,t in zip(x.domain,texts)])
        numeric=np.column_stack([np.log1p(global_n),np.log1p(plat_n),donor_n,lexical,lengths])
        return numeric

    def transform(self,x,in_train=False,view="all"):
        num=self.numeric(x,in_train=in_train)
        plat=self.platform.transform(x[["platform"]])
        qids,mapper=np.unique(x.query_id.to_numpy(),return_inverse=True)
        q=self.queries.loc[qids,"normalized"]
        lexical=self.reduce.transform(self.vector.transform(q))[mapper]
        parts=[num,plat]
        names=["global_popularity","platform_popularity","donor_count","domain_word_match","question_chars","question_words"]
        names+=list(self.platform.get_feature_names_out())
        if view in {"all","tfidf"}:
            parts.append(lexical);names += [f"tfidf_{i}" for i in range(lexical.shape[1])]
        if self.embedding is not None and view in {"all","sbert"}:
            sem=self.semantic.transform(self.embedding[qids])[mapper]
            parts.append(sem);names += [f"sbert_{i}" for i in range(sem.shape[1])]
        return np.column_stack(parts), names


def regressors():
    results={
        "Logistic":LogisticRegression(C=.4,max_iter=260),
        "LinearSVM":LinearSVC(C=.12,dual="auto",random_state=SEED),
        "RandomForest":RandomForestClassifier(n_estimators=55,max_depth=11,min_samples_leaf=16,n_jobs=3,random_state=SEED),
        "HistGradientBoosting":HistGradientBoostingClassifier(max_iter=100,learning_rate=.09,max_leaf_nodes=19,random_state=SEED),
        "MLP":MLPClassifier(hidden_layer_sizes=(32,),max_iter=22,early_stopping=False,random_state=SEED),
    }
    try:
        from lightgbm import LGBMClassifier
        results["LightGBM"]=LGBMClassifier(n_estimators=90,num_leaves=23,learning_rate=.065,verbosity=-1,n_jobs=3,random_state=SEED)
    except ImportError:pass
    try:
        from xgboost import XGBClassifier
        results["XGBoost"]=XGBClassifier(n_estimators=75,max_depth=4,learning_rate=.09,subsample=.9,
                                         n_jobs=3,random_state=SEED)
    except ImportError:pass
    return results


def score(model,matrix):
    if hasattr(model,"predict_proba"):return model.predict_proba(matrix)[:,1]
    return expit(model.decision_function(matrix))


def performance(s,pred):
    y=s.label
    ranked=s[["query_id","platform","domain","label"]].assign(p=pred).sort_values(
        ["query_id","platform","p","domain"],ascending=[True,True,False,True],kind="stable")
    groups=ranked.groupby(["query_id","platform"])
    n=groups.label.sum()
    hits=groups.head(TOP_K).groupby(["query_id","platform"]).label.sum().reindex(n.index,fill_value=0)
    valid=n.gt(0)
    return dict(rows=len(s),queries=s.query_id.nunique(),positive_rate=y.mean(),
                average_precision=average_precision_score(y,pred),roc_auc=roc_auc_score(y,pred),
                hit_at_5=hits[valid].gt(0).mean(),recall_at_5=(hits[valid]/n[valid]).mean(),rank_groups=int(valid.sum()))


def cohort(a,c,q):
    xx,coverage=select_candidates(a,c)
    xx=xx.sort_values(["query_id","platform","domain"]).reset_index(drop=True)
    n=(coverage.groupby("platform")[["candidate_count","actual_marked_domains","recoverable_domains"]].sum())
    n["recoverable_share"]=n.recoverable_domains/n.actual_marked_domains
    save("candidate_universe",n.reset_index())
    history=c[["query_id","platform","registered_domain","answer_id"]].drop_duplicates(["answer_id","registered_domain"]).merge(
        q[["query_id","family"]],on="query_id",validate="many_to_one").rename(columns={"registered_domain":"domain"})
    return xx,history


def cv_evaluation(model_map,train,build):
    from sklearn.base import clone
    groups=train.family
    rows=[]
    for fold,(left,right) in enumerate(GroupKFold(3).split(train,groups=groups),1):
        x,y=train.iloc[left],train.iloc[right]
        assert set(x.family).isdisjoint(y.family)
        feat=build().fit(x)
        aa,_=feat.transform(x,True)
        bb,_=feat.transform(y)
        scaler=StandardScaler().fit(aa)
        s_a,s_b=scaler.transform(aa),scaler.transform(bb)
        rows.append(dict(model="Popularity",fold=fold,**performance(y,bb[:,0])))
        for name,model in model_map.items():
            if "LightGBM" in name or "XGBoost" in name or "HistGradient" in name:aa0,bb0=aa,bb
            else:aa0,bb0=s_a,s_b
            runnable=clone(model).fit(aa0,x.label)
            rows.append(dict(model=name,fold=fold,**performance(y,score(runnable,bb0))))
    return save("selection_cv",pd.DataFrame(rows))


def transfer(train,test,build):
    platforms=sorted(train.platform.unique())
    rows=[]
    for ea in platforms:
        for eb in platforms:
            a=train[train.platform.eq(ea)].copy()
            b=test[test.platform.eq(eb)].copy()
            # For cross-platform rows keep only donor evidence available to
            # neither the training target nor the test target.
            for view in (a,b):
                view["donors"]=view.donors.map(lambda s:" ".join(k for k in s.split() if k not in {ea,eb}))
            a=a.loc[a.donors.ne("")];b=b.loc[b.donors.ne("")]
            if min(a.label.nunique(),b.label.nunique())<2:continue
            feat=build().fit(a)
            l,_=feat.transform(a,True,view="tfidf"); r,_=feat.transform(b,view="tfidf")
            scaler=StandardScaler().fit(l)
            clf=LogisticRegression(C=.4,max_iter=250).fit(scaler.transform(l),a.label)
            cross=performance(b,score(clf,scaler.transform(r)))
            reference=train[train.platform.eq(eb)].copy()
            reference["donors"]=reference.donors.map(lambda v:" ".join(k for k in v.split() if k not in {ea,eb}))
            reference=reference.loc[reference.donors.ne("")]
            local=build().fit(reference)
            zl,_=local.transform(reference,True,view="tfidf")
            zr,_=local.transform(b,view="tfidf")
            sc=StandardScaler().fit(zl)
            within=LogisticRegression(C=.4,max_iter=250).fit(sc.transform(zl),reference.label)
            ref=performance(b,score(within,sc.transform(zr)))
            rows.append(dict(train_platform=ea,test_platform=eb,scope="common admissible donors; unseen families",
                             same_test_within_platform_ap=ref["average_precision"],
                             transfer_ap_change=cross["average_precision"]-ref["average_precision"],**cross))
    save("platform_transfer",pd.DataFrame(rows))


def overlap_predictions(q,group_test):
    pair=pd.read_parquet(DERIVED/"pair_overlap.parquet").merge(q[["query_id","normalized"]],on="query_id",validate="many_to_one")
    records=[]
    for scope,frame in (("all_defined",pair.dropna(subset=["jaccard"])),
                        ("both_sources",pair.loc[pair.n_a.gt(0)&pair.n_b.gt(0)])):
        tr=frame.loc[~frame.family.isin(group_test)].copy()
        te=frame.loc[frame.family.isin(group_test)].copy()
        for s in (tr,te):s["pair"]=s.platform_a+" / "+s.platform_b
        v=TfidfVectorizer(ngram_range=(1,2),min_df=3,stop_words="english")
        lx=v.fit_transform(tr.normalized);rx=v.transform(te.normalized)
        p=OneHotEncoder(handle_unknown="ignore")
        a=p.fit_transform(tr[["pair"]]);b=p.transform(te[["pair"]])
        fit=Ridge(alpha=15).fit(sparse.hstack([lx,a]).tocsr(),tr.jaccard)
        methods={"overall_mean":np.repeat(tr.jaccard.mean(),len(te)),
                 "pair_mean":te.pair.map(tr.groupby("pair").jaccard.mean()).fillna(tr.jaccard.mean()).to_numpy(),
                 "ridge_pair_text":fit.predict(sparse.hstack([rx,b]).tocsr())}
        for name,pred in methods.items():
            records.append((scope,name,len(te),te.query_id.nunique(),mean_squared_error(te.jaccard,pred)**.5,r2_score(te.jaccard,pred)))
    save("supplement_overlap",pd.DataFrame(records,columns=["scope","model","test_rows","questions","rmse","r2"]))


def shap_or_permutation(model,x,y,names):
    rng=np.random.default_rng(SEED)
    n=min(len(y),1200)
    idx=rng.choice(len(y),n,replace=False)
    sample=x[idx,:];label=y.iloc[idx]
    base=average_precision_score(label,score(model,sample))
    terms={"popular":["global_popularity","platform_popularity"],"donors":["donor_count"],
           "text":[name for name in names if name.startswith(("tfidf_","sbert_","question"))],
           "platform":[name for name in names if name.startswith("platform_") and name!="platform_popularity"],
           "domain_match":["domain_word_match"]}
    rows=[]
    for group,fields in terms.items():
        cols=[names.index(n) for n in fields]
        for iteration in range(12):
            alt=sample.copy();alt[:,cols]=sample[rng.permutation(n)][:,cols]
            rows.append((group,iteration,base-average_precision_score(label,score(model,alt))))
    save("selection_permutation",pd.DataFrame(rows,columns=["feature_group","draw","ap_drop"]))
    try:
        import shap
        if type(model).__name__=="HistGradientBoostingClassifier":
            explainer=shap.TreeExplainer(model)
        elif type(model).__name__ in {"LGBMClassifier","XGBClassifier","RandomForestClassifier"}:
            explainer=shap.TreeExplainer(model)
        else:
            explainer=shap.LinearExplainer(model,sample[:100])
        raw=explainer(sample[:500],check_additivity=False).values if hasattr(explainer,"model") and "Tree" in type(explainer).__name__ else explainer(sample[:500]).values
        if raw.ndim==3:raw=raw[:,:,1]
        vals=np.abs(raw).mean(0)
        save("selection_shap",pd.DataFrame({"feature":names,"mean_absolute_shap":vals}).sort_values("mean_absolute_shap",ascending=False))
        return "executed"
    except (ImportError,ValueError,RuntimeError,AttributeError,TypeError,AssertionError) as error:
        return str(error)


def analyze():
    warnings.filterwarnings("ignore",message="X does not have valid feature names")
    LOG.mkdir(exist_ok=True,parents=True);MODELS.mkdir(exist_ok=True,parents=True)
    a=pd.read_parquet(DERIVED/"answers.parquet")
    c=pd.read_parquet(DERIVED/"links.parquet").query("marked").dropna(subset=["registered_domain"])
    a=a.loc[a.platform.isin(c.platform.unique())]
    q=pd.read_parquet(DERIVED/"queries.parquet")
    x,history=cohort(a,c,q)
    assert not x.duplicated(["query_id","platform","domain"]).any()
    assert all(p not in d.split() for p,d in x[["platform","donors"]].itertuples(index=False,name=None))
    f=GroupShuffleSplit(n_splits=1,test_size=.22,random_state=SEED)
    it,iv=next(f.split(x,groups=x.family))
    train=x.iloc[it].copy(); test=x.iloc[iv].copy()
    assert set(train.family).isdisjoint(test.family) and set(train.query_id).isdisjoint(test.query_id)
    parquet=x.assign(partition=np.where(x.index.isin(iv),"test","train"))
    parquet.to_parquet(DERIVED/"candidate_selection.parquet",index=False)
    save("selection_split",parquet.groupby("partition").agg(rows=("label","size"),positives=("label","sum"),
         queries=("query_id","nunique"),families=("family","nunique")).reset_index())
    emb,emb_status=fixed_embeddings(q)
    print("Sentence embeddings:",emb_status,flush=True)
    if emb is not None:
        np.save(DERIVED/"question_embeddings.npy",emb)
    else:
        (DERIVED/"question_embeddings.npy").unlink(missing_ok=True)
    def build():return Features(q,history,emb)
    models=regressors()
    from sklearn.base import clone
    if "LightGBM" in models:models["LightGBM_compact"]=clone(models["LightGBM"]).set_params(num_leaves=11,n_estimators=120)
    cv=cv_evaluation(models,train,build)
    validation=cv.groupby("model").average_precision.mean()
    winner=validation.drop(index="Popularity").idxmax()
    feat=build().fit(train)
    aa,names=feat.transform(train,True);bb,_=feat.transform(test)
    scaler=StandardScaler().fit(aa)
    rows=[]; fitted={}; predicted=[]
    for name in ["Popularity",*models]:
        use_scale=not any(w in name for w in ("LightGBM","XGBoost","HistGradient")) and name!="Popularity"
        a0,b0=(scaler.transform(aa),scaler.transform(bb)) if use_scale else (aa,bb)
        if name=="Popularity": pred=bb[:,0]
        else:
            est=clone(models[name]).fit(a0,train.label)
            pred=score(est,b0)
            fitted[name]=(est,b0,use_scale)
        rows.append(dict(model=name,cv_ap=validation[name],**performance(test,pred)))
        predicted.append(test[["query_id","platform","domain","label"]].assign(model=name,score=pred))
    save("selection_test",pd.DataFrame(rows).sort_values("cv_ap",ascending=False))
    condition=test.assign(target_has_source=test.set_index(["query_id","platform"]).index.isin(
        pd.MultiIndex.from_frame(history[["query_id","platform"]].drop_duplicates())))
    subset_rows=[]
    for predictions in predicted:
        for scope, mask in (("all_candidates",np.ones(len(test),dtype=bool)),("target_has_source",condition.target_has_source.to_numpy())):
            g=test.loc[mask]
            subset_rows.append(dict(model=predictions.model.iloc[0],scope=scope,**performance(g,predictions.score.to_numpy()[mask])))
    save("selection_conditional_test",pd.DataFrame(subset_rows))
    pd.concat(predicted,ignore_index=True).to_parquet(DERIVED/"selection_predictions.parquet",index=False)
    est,matrix,scaled=fitted[winner]
    joblib.dump(dict(model=est,scaler=scaler if scaled else None,features=feat,feature_names=names),MODELS/"citation_model.joblib",compress=2)
    ab=[]
    for variant in ["metadata","tfidf"]+(["sbert","all"] if emb is not None else []):
        v,_=feat.transform(train,True,view=variant);b,_=feat.transform(test,view=variant)
        sc=StandardScaler().fit(v)
        model=LogisticRegression(C=.4,max_iter=260).fit(sc.transform(v),train.label)
        ab.append(dict(features=variant,**performance(test,score(model,sc.transform(b)))))
    save("text_ablation",pd.DataFrame(ab))
    transfer(train,test,build)
    overlap_predictions(q,set(test.family))
    shap_status=shap_or_permutation(est,matrix,test.label,names)
    (LOG/"model_status.json").write_text(json.dumps(dict(winner=winner,sbert=emb_status,shap=shap_status,
         models=list(models),training_families=train.family.nunique(),test_families=test.family.nunique()),indent=2),encoding="utf-8")
    print("Selection winner:",winner,"SHAP:",shap_status,flush=True)


if __name__=="__main__":
    analyze()
