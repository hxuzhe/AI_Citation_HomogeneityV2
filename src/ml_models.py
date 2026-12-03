"""Predict marked-citation Jaccard using only pre-answer information."""
from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor,
    RandomForestRegressor, RandomForestClassifier, ExtraTreesClassifier)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from src.common import CONFIG, DATA, FEATURES, MODELS, SEED, frame, note, parquet, read, save
from src.feature_engineering import BASE_NUMERIC
from src.model_evaluation import classification, regression


def dataset():
    pairs=frame(DATA,"query_pair_similarity").dropna(subset=["jaccard"])
    q=frame(FEATURES,"query_features").sort_values("query_id")
    stored=FEATURES/"query_embeddings.npy"
    if stored.is_file():
        array=np.load(stored)
        assert len(array)==len(q)
        names=[f"sbert_{i:03d}" for i in range(array.shape[1])]
        q=pd.concat([q.reset_index(drop=True),pd.DataFrame(array,columns=names)],axis=1)
    keep=["query_id","query_family","assistant_a","assistant_b","answer_a","answer_b","domains_a","domains_b","jaccard","cosine","weighted_jaccard","overlap"]
    x=pairs[keep].merge(q.drop(columns=["query_family"]),on="query_id",validate="many_to_one")
    x["pair"]=x.assistant_a+" + "+x.assistant_b
    x=x.sort_values(["query_id","pair"]).reset_index(drop=True)
    return parquet(FEATURES,"ml_dataset",x)


def preprocessing(x,spec):
    branches=[]
    numeric=[key for key in BASE_NUMERIC if x[key].notna().any()]
    cats=["assistant_a","assistant_b","pair"]
    def tf(analyzer,grams,n):
        return Pipeline([("vector",TfidfVectorizer(analyzer=analyzer,ngram_range=grams,min_df=2,sublinear_tf=True,
                                                   stop_words="english" if analyzer=="word" else None,max_features=6500)),
                         ("reduce",TruncatedSVD(n_components=n,n_iter=4,random_state=SEED)),("scale",StandardScaler())])
    if "basic" in spec:
        branches += [("numeric",Pipeline([("fill",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
                     ("question_type",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["question_type"])]
    if "pair" in spec:
        branches.append(("pair",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cats))
    if "tfidf" in spec:
        branches += [("word",tf("word",(1,2),32),"query_norm"),("character",tf("char",(2,4),24),"query_norm")]
    if "topic" in spec:
        branches.append(("topic",Pipeline([("vector",TfidfVectorizer(stop_words="english",min_df=3,max_features=3200)),
                         ("nmf",NMF(n_components=8,init="nndsvda",max_iter=180,random_state=SEED)),("scale",StandardScaler())]),"query_norm"))
    names=[c for c in x if c.startswith("sbert_")]
    if "sbert" in spec and names:
        branches.append(("semantic",Pipeline([("reduce",TruncatedSVD(n_components=24,n_iter=4,random_state=SEED)),
                                               ("scale",StandardScaler())]),names))
    if not branches:
        raise ValueError("No usable feature groups")
    return ColumnTransformer(branches,remainder="drop",verbose_feature_names_out=True)


def pipe(x,model,spec,cache=True):
    return Pipeline([("prep",preprocessing(x,spec)),("model",model)],
                    memory=joblib.Memory(".runtime/ml_cache",verbose=0) if cache else None)


def models():
    r=SEED
    base={
        "Dummy":(DummyRegressor(strategy="mean"),{}),
        "OLS":(LinearRegression(),{}),
        "Ridge":(Ridge(alpha=10),{"alpha":[2,10,35]}),
        "Lasso":(Lasso(alpha=.001,max_iter=2200),{}),
        "ElasticNet":(ElasticNet(alpha=.001,l1_ratio=.5,max_iter=2200),{}),
        "KNN":(KNeighborsRegressor(n_neighbors=32,n_jobs=2),{}),
        "DecisionTree":(DecisionTreeRegressor(max_depth=7,min_samples_leaf=22,random_state=r),{}),
        "SVR":(SVR(C=.3,epsilon=.04,cache_size=360),{"C":[.15,.4,1],"epsilon":[.02,.05],"gamma":["scale"]}),
        "BayesianRidge":(BayesianRidge(),{}),
        "RandomForest":(RandomForestRegressor(n_estimators=65,n_jobs=2,random_state=r),
                        {"max_depth":[7,12,None],"min_samples_leaf":[6,15],"max_features":[.65,1.]}),
        "ExtraTrees":(ExtraTreesRegressor(n_estimators=65,n_jobs=2,random_state=r),
                      {"max_depth":[7,12,None],"min_samples_leaf":[5,12],"max_features":[.65,1.]}),
        "GradientBoosting":(GradientBoostingRegressor(n_estimators=85,max_depth=2,random_state=r),{}),
        "HistGradientBoosting":(HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=16,l2_regularization=2,random_state=r),{}),
        "MLP":(MLPRegressor(hidden_layer_sizes=(48,),max_iter=120,early_stopping=False,random_state=r),
               {"hidden_layer_sizes":[(32,),(64,),(48,24)],"alpha":[.004,.02],"max_iter":[100]})}
    classes={
        "Logistic":LogisticRegression(max_iter=600,class_weight="balanced",C=.2),
        "DecisionTree":DecisionTreeClassifier(max_depth=6,min_samples_leaf=20,class_weight="balanced",random_state=r),
        "RandomForest":RandomForestClassifier(n_estimators=90,max_depth=10,min_samples_leaf=8,class_weight="balanced",n_jobs=2,random_state=r),
        "ExtraTrees":ExtraTreesClassifier(n_estimators=90,max_depth=12,min_samples_leaf=8,class_weight="balanced",n_jobs=2,random_state=r),
        "SVM":SVC(C=.7,probability=False,class_weight="balanced",random_state=r),
        "MLP":MLPClassifier(hidden_layer_sizes=(48,),max_iter=120,early_stopping=False,random_state=r)}
    missing=[]
    try:
        from xgboost import XGBClassifier, XGBRegressor
        base["XGBoost"]=(XGBRegressor(n_estimators=80,n_jobs=2,random_state=r),
                         {"max_depth":[2,4,6],"learning_rate":[.04,.09],"min_child_weight":[4,10]})
        classes["XGBoost"]=XGBClassifier(n_estimators=100,max_depth=4,n_jobs=2,random_state=r)
    except (ImportError,OSError) as exc:
        missing.append(("XGBoost",str(exc)))
    try:
        from lightgbm import LGBMClassifier,LGBMRegressor
        base["LightGBM"]=(LGBMRegressor(n_estimators=80,n_jobs=2,verbosity=-1,random_state=r),
                          {"num_leaves":[9,17,29],"learning_rate":[.04,.08],"min_child_samples":[15,35]})
        classes["LightGBM"]=LGBMClassifier(n_estimators=100,num_leaves=17,n_jobs=2,verbosity=-1,class_weight="balanced",random_state=r)
    except (ImportError,OSError) as exc:
        missing.append(("LightGBM",str(exc)))
    try:
        from catboost import CatBoostClassifier,CatBoostRegressor
        base["CatBoost"]=(CatBoostRegressor(iterations=90,thread_count=2,verbose=False,allow_writing_files=False,random_seed=r),
                          {"depth":[3,5,6],"learning_rate":[.05,.12],"l2_leaf_reg":[4,12]})
        classes["CatBoost"]=CatBoostClassifier(iterations=100,depth=5,thread_count=2,verbose=False,
                            auto_class_weights="Balanced",allow_writing_files=False,random_seed=r)
    except (ImportError,OSError) as exc:
        missing.append(("CatBoost",str(exc)))
    return base,classes,missing


def evaluate_classification(x,tr,te,folds,classes,spec):
    y=x.jaccard
    def threshold(v):
        q=v.quantile(.75)
        if q==0:
            return np.nextafter(0,1),"positive_overlap_fallback"
        return q,"training_q75"
    cut,rule=threshold(y.iloc[tr])
    rows,fold_rows,predictions=[],[],[]
    def prob(m,values):
        if hasattr(m,"predict_proba"): return m.predict_proba(values)[:,1]
        from scipy.special import expit
        return expit(m.decision_function(values))
    for label,est in classes.items():
        for i,(a,b) in enumerate(folds,1):
            inflow,outflow=tr[a],tr[b]
            local,_=threshold(y.iloc[inflow])
            fit=pipe(x,clone(est),spec).fit(x.iloc[inflow],y.iloc[inflow].ge(local).astype(int))
            fold_rows.append({"model":label,"fold":i,"cutoff":local,
                              **classification(y.iloc[outflow].ge(local),prob(fit,x.iloc[outflow]))})
        fit=pipe(x,clone(est),spec).fit(x.iloc[tr],y.iloc[tr].ge(cut).astype(int))
        p=prob(fit,x.iloc[te])
        rows.append({"model":label,"threshold":cut,"threshold_rule":rule,"train_positive":y.iloc[tr].ge(cut).mean(),
                     "test_positive":y.iloc[te].ge(cut).mean(),**classification(y.iloc[te].ge(cut),p)})
        joblib.dump(fit,MODELS/f"classification_{label}.joblib",compress=2)
        predictions.append(x.iloc[te][["query_id","pair"]].assign(model=label,actual=y.iloc[te].ge(cut).astype(int),score=p))
    save("classification_performance",pd.DataFrame(rows))
    save("classification_cv",pd.DataFrame(fold_rows))
    parquet(FEATURES,"classification_test_predictions",pd.concat(predictions))


@threadpool_limits.wrap(limits=3)
def analyze():
    x=dataset(); y=x.jaccard
    groups=x.query_family
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=CONFIG["test_size"],random_state=SEED).split(x,y,groups))
    assert set(groups.iloc[tr]).isdisjoint(groups.iloc[te])
    assert set(x.query_id.iloc[tr]).isdisjoint(x.query_id.iloc[te])
    folds=list(GroupKFold(CONFIG["folds"]).split(x.iloc[tr],y.iloc[tr],groups.iloc[tr]))
    fold_no=np.zeros(len(x),dtype=int)
    for i,(a,b) in enumerate(folds,1):
        assert set(groups.iloc[tr[a]]).isdisjoint(groups.iloc[tr[b]])
        fold_no[tr[b]]=i
    split=x[["query_id","query_family","pair"]].assign(cv_fold=fold_no,partition=np.where(fold_no==0,"test","train"))
    save("ml_split_summary",split.groupby("partition").agg(rows=("query_id","size"),queries=("query_id","nunique"),families=("query_family","nunique")).reset_index())
    parquet(FEATURES,"ml_split",split)
    spec="basic+tfidf+topic+pair+sbert"
    regs,classes,missing=models()
    save("ml_unavailable_packages",pd.DataFrame(missing,columns=["package","reason"]))
    data,cvdata,searchlog,predictions=[],[],[],[]
    chosen={}
    raw=x.iloc[tr]; test=x.iloc[te]
    for name,(est,grid) in regs.items():
        print(f"Fitting {name}",flush=True)
        start=time.monotonic()
        fit=pipe(x,est,spec)
        with warnings.catch_warnings(record=True) as alerts:
            warnings.simplefilter("always")
            if grid:
                params={"model__"+k:v for k,v in grid.items()}
                common=dict(cv=folds,scoring="neg_root_mean_squared_error",refit=True,error_score="raise",n_jobs=1)
                search=(GridSearchCV(fit,params,**common) if name=="Ridge" else RandomizedSearchCV(
                    fit,params,n_iter=CONFIG["search_iterations"],random_state=SEED,**common))
                search.fit(raw,y.iloc[tr])
                best=search.best_estimator_; score=-search.best_score_
                params=search.best_params_
                for j,result in enumerate(search.cv_results_["params"]):
                    row={"model":name,"parameters":json.dumps(result),"cv_rmse":-search.cv_results_["mean_test_score"][j],
                         "rank":search.cv_results_["rank_test_score"][j]}
                    row.update({f"fold_{i+1}_rmse":-search.cv_results_[f"split{i}_test_score"][j] for i in range(len(folds))})
                    searchlog.append(row)
                cvpoints=[-search.cv_results_[f"split{i}_test_score"][search.best_index_] for i in range(len(folds))]
            else:
                val=cross_validate(fit,raw,y.iloc[tr],cv=folds,scoring="neg_root_mean_squared_error",error_score="raise")
                cvpoints=-val["test_score"]; score=np.mean(cvpoints); params={}
                best=fit.fit(raw,y.iloc[tr])
        p=best.predict(test)
        model_path=MODELS/f"regression_{name}.joblib"
        best.memory=None
        joblib.dump(best,model_path,compress=2)
        chosen[name]=(score,model_path)
        cvdata.extend({"model":name,"fold":i,"cv_rmse":v} for i,v in enumerate(cvpoints,1))
        data.append({"model":name,"cv_rmse":score,"best_params":json.dumps(params),"fit_seconds":time.monotonic()-start,
                     "warning_count":len(alerts),"warning_types":", ".join(sorted({type(a.message).__name__ for a in alerts})),
                     "out_of_bounds":int(((p<0)|(p>1)).sum()),**{f"raw_{k}":v for k,v in regression(y.iloc[te],p).items()},
                     **{f"clipped_{k}":v for k,v in regression(y.iloc[te],p.clip(0,1)).items()}})
        predictions.append(test[["query_id","pair"]].assign(model=name,observed=y.iloc[te],predicted=p,clipped=p.clip(0,1)))
        save("regression_performance",pd.DataFrame(data).sort_values("cv_rmse"))
        save("regression_cv_folds",pd.DataFrame(cvdata))
    save("regression_parameter_search",pd.DataFrame(searchlog))
    parab=parquet(FEATURES,"regression_test_predictions",pd.concat(predictions))
    winner=min(chosen,key=lambda name:chosen[name][0])
    note("model_selection",{"winner":winner,"model_file":str(chosen[winner][1]),"criterion":"training GroupKFold raw RMSE",
                            "features":spec,"validation":"groups query_family; unseen families only","seed":SEED})
    evaluate_classification(x,tr,te,folds,classes,spec)
    return pd.DataFrame(data).sort_values("cv_rmse")
