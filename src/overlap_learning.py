"""Fit pre-answer similarity models with family-isolated folds."""
from pathlib import Path
import math
import re
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor, RandomForestClassifier, ExtraTreesClassifier)
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score, explained_variance_score,
                            average_precision_score, roc_auc_score, accuracy_score, precision_score,
                            recall_score, f1_score, confusion_matrix)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterGrid, ParameterSampler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR, SVC
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

from src.data import DERIVED, SEED, save

BASE = ["characters","words","average_word","richness","question_mark","numbers","complexity"]
CATS = ["question_type","platform_a","platform_b","platform_pair"]


def describe(text):
    words=re.findall(r"[\w']+",text.lower())
    n=len(words)
    avg=np.mean([len(w) for w in words]) if n else 0
    first=words[0] if n else ""
    qtype=first if first in {"who","how","what","when","where","why","which","can","are","is","should"} else "other"
    return len(text),n,avg,len(set(words))/max(n,1),int("?" in text),len(re.findall(r"\b\d+(?:\.\d+)?\b",text)), n*avg,qtype


def make_features(group="all", semantic=()):
    patterns={
        "all": ("basic","question_type","pair","word","char","topic","sbert"),
        "basic": ("basic","question_type"),
        "topic": ("topic",),
        "tfidf": ("word","char"),
        "sbert": ("sbert",),
        "basic_pair": ("basic","question_type","pair"),
        "text_pair": ("basic","question_type","pair","word","char","topic"),
        "pair": ("pair",),
    }
    active=patterns[group]
    encoder=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
    transforms=[]
    if "basic" in active: transforms.append(("basic",StandardScaler(),BASE))
    if "question_type" in active: transforms.append(("type",clone(encoder),CATS[:1]))
    if "pair" in active: transforms.append(("pair",clone(encoder),CATS[1:]))
    if "word" in active:
        transforms.append(("word",make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=10000),
                                                TruncatedSVD(50,n_iter=4,random_state=SEED),StandardScaler()),"normalized"))
    if "char" in active:
        transforms.append(("char",make_pipeline(TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=3,max_features=11000),
                                                TruncatedSVD(30,n_iter=4,random_state=SEED),StandardScaler()),"normalized"))
    if "topic" in active:
        transforms.append(("topic",make_pipeline(TfidfVectorizer(min_df=3,stop_words="english",max_features=4500),
                                     NMF(n_components=8,init="nndsvda",max_iter=100,random_state=SEED),
                                     StandardScaler()),"normalized"))
    if "sbert" in active and len(semantic):
        transforms.append(("sbert",make_pipeline(TruncatedSVD(24,random_state=SEED),StandardScaler()),list(semantic)))
    return ColumnTransformer(transforms)


def models():
    common=dict(random_state=SEED)
    reg={
        "Dummy":DummyRegressor(), "Linear":LinearRegression(), "Ridge":Ridge(alpha=8),
        "Lasso":Lasso(alpha=.001), "ElasticNet":ElasticNet(alpha=.002,l1_ratio=.35), "BayesianRidge":BayesianRidge(),
        "KNN":KNeighborsRegressor(n_neighbors=25,n_jobs=2), "DecisionTree":DecisionTreeRegressor(max_depth=6,**common),
        "SVR":SVR(C=.15,epsilon=.045), "RandomForest":RandomForestRegressor(n_estimators=60,max_depth=9,n_jobs=2,**common),
        "ExtraTrees":ExtraTreesRegressor(n_estimators=60,max_depth=9,n_jobs=2,**common),
        "GradientBoosting":GradientBoostingRegressor(n_estimators=65,max_depth=2,**common),
        "HistGradientBoosting":HistGradientBoostingRegressor(max_iter=90,max_leaf_nodes=15,**common),
        "MLP":MLPRegressor(hidden_layer_sizes=(32,),max_iter=85,alpha=.05,**common),
    }
    balanced=dict(class_weight="balanced",**common)
    clf={"Logistic":LogisticRegression(max_iter=350,**balanced),"DecisionTree":DecisionTreeClassifier(max_depth=6,**balanced),
         "RandomForest":RandomForestClassifier(n_estimators=75,max_depth=9,n_jobs=2,**balanced),
         "ExtraTrees":ExtraTreesClassifier(n_estimators=75,max_depth=9,n_jobs=2,**balanced),
         "SVM":SVC(C=1,class_weight="balanced"),
         "MLP":MLPClassifier(hidden_layer_sizes=(32,),max_iter=95,**common)}
    issues=[]
    for module, name, params in (
        ("xgboost","XGB",dict(n_estimators=85,max_depth=4,learning_rate=.06,n_jobs=2,**common)),
        ("lightgbm","LGBM",dict(n_estimators=85,num_leaves=18,verbosity=-1,n_jobs=2,**common)),
        ("catboost","CatBoost",dict(iterations=85,depth=5,learning_rate=.08,verbose=False,thread_count=2,
                                     allow_writing_files=False,**common)),
    ):
        try:
            lib=__import__(module)
            reg[module]=getattr(lib,name+"Regressor")(**params)
            clf[module]=getattr(lib,name+"Classifier")(**params)
        except (ImportError,OSError) as error:
            issues.append((module,str(error)))
    return reg,clf,issues


SEARCH={
    "RandomForest":{"max_depth":[5,9,14],"min_samples_leaf":[3,12,24]},
    "ExtraTrees":{"max_depth":[5,9,14],"min_samples_leaf":[1,8,20]},
    "xgboost":{"max_depth":[2,4,6],"learning_rate":[.025,.065,.12]},
    "lightgbm":{"num_leaves":[8,18,30],"min_child_samples":[15,35]},
    "catboost":{"depth":[3,5,7],"l2_leaf_reg":[2,6]},
    "SVR":{"C":[.08,.3],"epsilon":[.025,.06]},
    "MLP":{"hidden_layer_sizes":[(24,),(48,)],"alpha":[.01,.1]},
}


def matrices(data, folds, group, semantic):
    output=[]
    for tr, va in folds:
        fit, val = data.iloc[tr], data.iloc[va]
        assert set(fit.family).isdisjoint(val.family)
        feature = make_features(group,semantic)
        output.append((feature.fit_transform(fit),feature.transform(val),fit.jaccard.to_numpy(),val.jaccard.to_numpy()))
    return output


def regression_scores(y, prediction):
    mse=mean_squared_error(y,prediction)
    return mean_absolute_error(y,prediction),mse,math.sqrt(mse),r2_score(y,prediction),explained_variance_score(y,prediction)


def classification_scores(y, score, prediction):
    return (accuracy_score(y,prediction),precision_score(y,prediction,zero_division=0),
            recall_score(y,prediction,zero_division=0),f1_score(y,prediction,zero_division=0),
            roc_auc_score(y,score),average_precision_score(y,score),*confusion_matrix(y,prediction,labels=[0,1]).ravel())


def binary_cut(y):
    return max(np.quantile(y,.75),np.nextafter(0,1))


def classification_outputs(model,x):
    score = model.predict_proba(x)[:,1] if hasattr(model,"predict_proba") else model.decision_function(x)
    return score,model.predict(x).ravel()


def analyze():
    warnings.filterwarnings("ignore",category=ConvergenceWarning,module="sklearn")
    q=pd.read_parquet(DERIVED/"queries.parquet")
    feature=pd.DataFrame(q["query"].map(describe).tolist(),columns=BASE+["question_type"])
    q=pd.concat([q,feature],axis=1)
    q.to_parquet(DERIVED/"query_text_features.parquet",index=False)
    semantic=[]
    embedded=DERIVED/"question_embeddings.npy"
    if embedded.exists():
        v=np.load(embedded)
        semantic=[f"embedding_{i}" for i in range(v.shape[1])]
        q=pd.concat([q,pd.DataFrame(v,columns=semantic)],axis=1)
    frame=pd.read_parquet(DERIVED/"pair_overlap.parquet").query("n_a>0 and n_b>0")
    frame=frame[["query_id","platform_a","platform_b","jaccard"]].merge(q,on="query_id",validate="many_to_one")
    frame["platform_pair"]=frame.platform_a+" / "+frame.platform_b
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.23,random_state=SEED).split(frame,groups=frame.family))
    train,test=frame.iloc[tr],frame.iloc[te]
    assert set(train.family).isdisjoint(test.family)
    frame[["query_id","family","platform_pair","jaccard"]].assign(
        partition=np.where(np.isin(np.arange(len(frame)),tr),"train","test")).to_parquet(DERIVED/"pair_model_split.parquet",index=False)
    f=list(GroupKFold(3).split(train,groups=train.family))
    folds=matrices(train,f,"all",semantic)
    prep=make_features("all",semantic)
    xt,xv=prep.fit_transform(train),prep.transform(test)
    yt,yv=train.jaccard.to_numpy(),test.jaccard.to_numpy()
    reg,clf,issues=models()
    tune,cv,tests,chosen,predictions=[],[],[],{},[]
    print("Overlap regression:",len(yt),"train /",len(yv),"test",flush=True)
    for name, estimator in reg.items():
        space=SEARCH.get(name)
        if not space:
            candidates=[{}]
        elif name in {"SVR","MLP"}:
            candidates=[{},*ParameterGrid(space)]
        else:
            candidates=[{},*ParameterSampler(space,n_iter=4,random_state=SEED)]
        means=[]
        for params in candidates:
            errors=[]
            for fold,(a,b,y,z) in enumerate(folds,1):
                p=clone(estimator).set_params(**params).fit(a,y).predict(b).ravel()
                rmse=math.sqrt(mean_squared_error(z,p))
                errors.append(rmse)
                tune.append((name,json.dumps(params),fold,rmse))
            means.append(np.mean(errors))
        best=int(np.argmin(means))
        actual=clone(estimator).set_params(**candidates[best]).fit(xt,yt)
        chosen[name]=actual
        cv.append((name,means[best],json.dumps(candidates[best])))
        p=actual.predict(xv).ravel()
        predictions.append(pd.DataFrame({"model":name,"query_id":test.query_id,"platform_pair":test.platform_pair,
                                         "actual":yv,"prediction":p}))
        for kind, values in [("raw",p),("clipped",p.clip(0,1))]:
            tests.append((name,kind,len(yv),int(np.sum((p<0)|(p>1))),*regression_scores(yv,values)))
        print("Overlap regression",name,round(means[best],4),flush=True)
    order=save("overlap_regression_cv",pd.DataFrame(cv,columns=["model","cv_rmse","parameters"]).sort_values("cv_rmse"))
    winner=order.model.iloc[0]
    joblib.dump(dict(preprocessor=prep,model=chosen[winner],semantic_columns=semantic),Path("outputs/models/overlap_regressor.joblib"))
    pd.concat(predictions).to_parquet(DERIVED/"overlap_predictions.parquet",index=False)
    save("overlap_regression_search",pd.DataFrame(tune,columns=["model","parameters","fold","rmse"]))
    save("overlap_regression_test",pd.DataFrame(tests,columns=["model","predictions","rows","outside","mae","mse","rmse","r2","ev"]))
    selected=clone(chosen[winner])
    classify(clf,folds,xt,xv,yt,yv)
    generalize(frame,train,test,selected,semantic)
    explain(prep,selected,xt,xv,yt,yv)
    if issues: save("overlap_optional_models",pd.DataFrame(issues,columns=["model","issue"]))
    print("Overlap modelling complete",flush=True)


def classify(models,folds,xt,xv,yt,yv):
    records=[]
    cutoff=binary_cut(yt)
    actual=yv>=cutoff
    for name,estimator in models.items():
        fold_ap=[]
        for a,b,y,z in folds:
            edge=binary_cut(y)
            model=clone(estimator).fit(a,y>=edge)
            score,_=classification_outputs(model,b)
            fold_ap.append(average_precision_score(z>=edge,score))
        model=clone(estimator).fit(xt,yt>=cutoff)
        score,p=classification_outputs(model,xv)
        records.append((name,np.mean(fold_ap),cutoff,actual.mean(),*classification_scores(actual,score,p)))
    save("overlap_classification",pd.DataFrame(records,columns=["model","cv_ap","training_cutoff","test_positive_share",
        "accuracy","precision","recall","f1","roc_auc","pr_auc","tn","fp","fn","tp"]).sort_values("cv_ap",ascending=False))


def generalize(frame, train, test, estimator, semantic):
    ablation=[]
    folds=list(GroupKFold(3).split(train,groups=train.family))
    for group in ("basic","topic","tfidf","sbert","basic_pair","text_pair","all"):
        if group=="sbert" and not semantic: continue
        dev=[math.sqrt(mean_squared_error(z,clone(estimator).fit(a,y).predict(b)))
             for a,b,y,z in matrices(train,folds,group,semantic)]
        prep=make_features(group,semantic)
        model=clone(estimator).fit(prep.fit_transform(train),train.jaccard)
        score=model.predict(prep.transform(test))
        ablation.append((group,len(test),np.mean(dev),*regression_scores(test.jaccard,score)))
    cols=["rows","mae","mse","rmse","r2","ev"]
    save("overlap_ablation",pd.DataFrame(ablation,columns=["features","rows","cv_rmse",*cols[1:]]))
    rows=[]
    def estimate(design, target, source, fitting, validation):
        if len(fitting)<70 or len(validation)<25: return
        assert set(fitting.family).isdisjoint(validation.family)
        prep=make_features("basic_pair",semantic)
        model=Ridge(alpha=10).fit(prep.fit_transform(fitting),fitting.jaccard)
        prediction=model.predict(prep.transform(validation))
        rows.append((design,target,source,len(fitting),fitting.family.nunique(),validation.family.nunique(),
                     len(validation),*regression_scores(validation.jaccard,prediction)))
    pairs=sorted(frame.platform_pair.unique())
    for source in pairs:
        f=train.loc[train.platform_pair.eq(source)]
        for target in pairs:
            estimate("pair_to_pair",target,source,f,test.loc[test.platform_pair.eq(target)])
    for platform in sorted(set(frame.platform_a)|set(frame.platform_b)):
        pertains=lambda x: x.platform_a.eq(platform)|x.platform_b.eq(platform)
        estimate("leave_assistant_out",platform,"other platforms",train.loc[~pertains(train)],test.loc[pertains(test)])
    for topic in sorted(frame.topic.unique()):
        estimate("leave_topic_out",str(topic),"other descriptive topics",
                 train.loc[train.topic.ne(topic)],test.loc[test.topic.eq(topic)])
    save("overlap_transfer",pd.DataFrame(rows,columns=["design","target","source","train_rows","train_families","test_families",*cols]))
    robust=[]
    for seed,fraction,k in [(SEED,.23,3),(17,.20,3),(31,.30,3),(53,.25,5)]:
        tr,te=next(GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=seed).split(frame,groups=frame.family))
        fit,val=frame.iloc[tr],frame.iloc[te]
        folds=GroupKFold(k).split(fit,groups=fit.family)
        errors=[math.sqrt(mean_squared_error(z,Ridge(alpha=10).fit(a,y).predict(b)))
                for a,b,y,z in matrices(fit,folds,"text_pair",semantic)]
        prep=make_features("text_pair",semantic)
        model=Ridge(alpha=10).fit(prep.fit_transform(fit),fit.jaccard)
        robust.append((seed,fraction,k,np.mean(errors),len(val),*regression_scores(val.jaccard,model.predict(prep.transform(val)))))
    save("overlap_split_robustness",pd.DataFrame(robust,columns=["seed","fraction","folds","cv_rmse",*cols]))


def explain(prep, estimator, xt, xv, yt, yv):
    from sklearn.inspection import permutation_importance
    baseline=clone(estimator).fit(xt,yt)
    linear=Ridge(alpha=8).fit(xt,yt)
    tree=RandomForestRegressor(n_estimators=35,max_depth=8,n_jobs=2,random_state=SEED).fit(xt,yt)
    n=len(yv)
    index=np.random.default_rng(SEED).choice(n,min(n,800),replace=False)
    columns=prep.output_indices_
    labels=[f"axis_{i}" for i in range(xt.shape[1])]
    for key, sl in columns.items():
        if key=="remainder":continue
        labels[sl]=BASE if key=="basic" else [f"{key}_{i}" for i in range(sl.stop-sl.start)]
    p=permutation_importance(baseline,xv[index],yv[index],n_repeats=4,random_state=SEED,scoring="neg_root_mean_squared_error")
    save("overlap_importance",pd.DataFrame({"feature":labels,"increase_rmse":p.importances_mean,"sd":p.importances_std})
         .sort_values("increase_rmse",ascending=False))
    rows=[]
    for col in (0,1,6):
        grid=np.quantile(xt[:,col],np.linspace(.05,.95,12))
        for value in np.unique(grid):
            base=xv[index].copy()
            base[:,col]=value
            y=baseline.predict(base).ravel()
            rows.extend((labels[col],value,i,v) for i,v in enumerate(y))
    ice=pd.DataFrame(rows,columns=["feature","standardized_value","observation","prediction"])
    ice.to_parquet(DERIVED/"overlap_ice.parquet",index=False)
    save("overlap_pdp",ice.groupby(["feature","standardized_value"]).prediction.agg(["mean","median","std"]).reset_index())
    try:
        import shap
        background=xt[:40]
        examples=xv[index[:100]]
        experiments={"tree":shap.TreeExplainer(tree)(examples).values,
                     "linear":shap.LinearExplainer(linear,background)(examples).values,
                     "kernel":shap.KernelExplainer(baseline.predict,background[:16]).shap_values(examples[:4],nsamples=170,silent=True)}
        df=pd.DataFrame([(method,name,importance) for method,values in experiments.items()
                         for name,importance in zip(labels,np.abs(values).mean(axis=0))],
                        columns=["explainer","feature","mean_abs_shap"])
        save("overlap_shap",df.sort_values(["explainer","mean_abs_shap"],ascending=[True,False]))
    except (ImportError,ValueError,RuntimeError,AttributeError) as error:
        save("overlap_shap_unavailable",pd.DataFrame([str(error)],columns=["reason"]))
