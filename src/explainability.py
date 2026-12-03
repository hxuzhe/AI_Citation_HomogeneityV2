"""Predictive attribution on a held-out set with training-only background."""
import json
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.common import FIGURES, LOGS, MODELS, SEED, note, read, save
from src.ml_extensions import load_split
from src.model_evaluation import regression
from src.feature_engineering import BASE_NUMERIC


def output(fig,name):
    d=FIGURES/"shap"; d.mkdir(exist_ok=True,parents=True)
    for ext in ("png","pdf"):fig.savefig(d/f"{name}.{ext}",dpi=170,bbox_inches="tight")
    plt.close(fig)


def native_permutation(x,test,y,predict):
    features={"assistant_pair":["assistant_a","assistant_b","pair"],"query_text_all_NLP":["query_norm"]}
    for k in BASE_NUMERIC:
        if x[k].notna().any():features[k]=[k]
    features["word_char_and_topic"]=["query_norm"]
    features["question_type"]=["question_type"]
    sbert=[v for v in x if v.startswith("sbert_")]
    if sbert: features["SBERT_only"]=sbert
    features["query_text_all_NLP"]=["query_norm","question_type",*sbert,*[k for k in BASE_NUMERIC if x[k].notna().any()]]
    baseline=regression(y,predict(test))["rmse"]
    rng=np.random.default_rng(SEED)
    rows=[]
    for group,cols in features.items():
        for i in range(8):
            trial=test.copy()
            if group=="assistant_pair":
                trial[cols]=test[cols].iloc[rng.permutation(len(test))].to_numpy()
            else:
                per_query=test[["query_id",*cols]].drop_duplicates("query_id").set_index("query_id")
                scrambled=per_query.iloc[rng.permutation(len(per_query))].set_axis(per_query.index)
                trial[cols]=scrambled.loc[trial.query_id,cols].to_numpy()
            rows.append((group,i,regression(y,predict(trial))["rmse"]-baseline))
    d=pd.DataFrame(rows,columns=["group","repeat","rmse_increase"])
    tab=d.groupby("group").rmse_increase.agg(["mean","std"]).reset_index().sort_values("mean",ascending=False)
    save("permutation_importance_repeats",d)
    save("permutation_importance",tab)
    fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
    order=tab.iloc[::-1]
    ax.barh(order.group,order["mean"],xerr=order["std"],color="#345F88")
    ax.axvline(0,color="grey",lw=1)
    ax.set(title="Holdout permutation importance",xlabel="Increase in RMSE")
    output(fig,"permutation_importance")


def partial_effects(x,test,predict):
    rng=np.random.default_rng(SEED)
    sample=test.iloc[rng.choice(len(test),size=min(240,len(test)),replace=False)].copy()
    rows=[]
    for k in ("query_length","query_complexity","named_entities"):
        if not x[k].notna().any():continue
        values=np.unique(np.quantile(x[k].dropna(),np.linspace(.05,.95,13)).astype(int))
        if len(values)<2:continue
        fig,ax=plt.subplots(figsize=(7,4.3),layout="constrained")
        predictions=[]
        for val in values:
            a=predict(sample.assign(**{k:val}));predictions.append(a)
            for i,score in enumerate(a):rows.append((k,val,i,score))
        paths=np.asarray(predictions)
        for track in paths[:,:28].T:ax.plot(values,track,color="#86A3BA",alpha=.22)
        ax.plot(values,paths.mean(axis=1),color="#224F73",lw=3,label="Partial dependence")
        ax.legend()
        ax.set(title="Partial dependence and individual predictions",xlabel=k.replace("_"," "),ylabel="Predicted Jaccard")
        output(fig,"pdp_ice_"+k)
    save("pdp_ice_values",pd.DataFrame(rows,columns=["feature","value","row","prediction"]))


@threadpool_limits.wrap(limits=3)
def analyze():
    x,tr,te,_=load_split()
    info=json.loads((LOGS/"model_selection.json").read_text(encoding="utf-8"))
    winner=joblib.load(info["model_file"])
    native_permutation(x,x.iloc[te],x.jaccard.iloc[te],winner.predict)
    partial_effects(x.iloc[tr],x.iloc[te],winner.predict)
    messages=[]; summaries=[]
    try:
        import shap
    except ImportError as exc:
        note("shap_status",{"error":str(exc)})
        return
    rng=np.random.default_rng(SEED)
    train=x.iloc[rng.choice(tr,100,replace=False)]
    test=x.iloc[rng.choice(te,min(240,len(te)),replace=False)]
    model_rank=read("regression_performance")
    tree_names=["RandomForest","ExtraTrees","GradientBoosting","HistGradientBoosting","XGBoost","LightGBM","CatBoost","DecisionTree"]
    tree_names=model_rank.loc[model_rank.model.isin(tree_names)].sort_values("cv_rmse").model.tolist()
    names=tree_names+["Ridge",info["winner"]]
    done=set()
    for name in names:
        method="TreeExplainer" if name in tree_names else "LinearExplainer"
        if name==names[-1] and method in done and "KernelExplainer" not in done and name==info["winner"]:
            method="KernelExplainer"
        elif method in done:
            continue
        try:
            pipe=joblib.load(MODELS/f"regression_{name}.joblib")
            prep=pipe.named_steps["prep"]; est=pipe.named_steps["model"]
            names_out=prep.get_feature_names_out()
            back=prep.transform(train); vals=prep.transform(test)
            if method=="TreeExplainer":
                explainer=shap.TreeExplainer(est)
                values=explainer(vals,check_additivity=False)
            elif method=="LinearExplainer":
                explainer=shap.LinearExplainer(est,back)
                values=explainer(vals)
            else:
                explainer=shap.KernelExplainer(est.predict,back[:18])
                vals=vals[:10]
                phi=explainer.shap_values(vals,nsamples=100,silent=True,l1_reg="num_features(10)")
                values=shap.Explanation(values=phi,base_values=np.repeat(explainer.expected_value,len(vals)),data=vals)
            values.feature_names=list(names_out)
            abs_mean=np.abs(values.values).mean(0)
            summaries.extend(dict(method=method,model=name,feature=feature,group=feature.split("__")[0],mean_abs_shap=value)
                             for feature,value in zip(names_out,abs_mean))
            if method=="TreeExplainer":
                shap.plots.beeswarm(values,max_display=14,show=False); output(plt.gcf(),"summary")
                shap.plots.bar(values,max_display=14,show=False); output(plt.gcf(),"bar")
                shap.plots.waterfall(values[0],max_display=13,show=False); output(plt.gcf(),"waterfall")
                numeric=[i for i,s in enumerate(names_out) if s=="numeric__query_length"]
                shap.plots.scatter(values[:,numeric[0] if numeric else int(abs_mean.argmax())],show=False); output(plt.gcf(),"dependence")
            done.add(method)
            messages.append(dict(model=name,method=method,status="executed",rows=len(vals)))
        except (ValueError,TypeError,ImportError,AttributeError,RuntimeError,AssertionError,IndexError) as exc:
            messages.append(dict(model=name,method=method,status="unavailable",detail=str(exc)))
    # Run a model-agnostic explainer even when the winner was not a tree or Ridge.
    if "KernelExplainer" not in done:
        try:
            prep=winner.named_steps["prep"]; est=winner.named_steps["model"]
            background=prep.transform(train.iloc[:18]); vals=prep.transform(test.iloc[:10])
            explainer=shap.KernelExplainer(est.predict,background)
            phi=explainer.shap_values(vals,nsamples=100,silent=True,l1_reg="num_features(10)")
            summaries.extend(dict(method="KernelExplainer",model=info["winner"],feature=f,group=f.split("__")[0],mean_abs_shap=v)
                             for f,v in zip(prep.get_feature_names_out(),np.abs(phi).mean(0)))
            messages.append(dict(model=info["winner"],method="KernelExplainer",status="executed",rows=len(vals)))
        except (ValueError,TypeError,ImportError,AttributeError,RuntimeError,AssertionError,IndexError) as exc:
            messages.append(dict(model=info["winner"],method="KernelExplainer",status="unavailable",detail=str(exc)))
    note("shap_status",{"methods":messages})
    save("shap_runtime",pd.DataFrame(messages))
    tab=pd.DataFrame(summaries)
    if not tab.empty:
        save("shap_feature_importance",tab.sort_values(["method","mean_abs_shap"],ascending=[True,False]))
        save("shap_group_importance",tab.groupby(["method","model","group"]).mean_abs_shap.sum().reset_index()
             .sort_values(["method","mean_abs_shap"],ascending=[True,False]))
    return tab
