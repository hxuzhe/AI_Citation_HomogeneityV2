"""Fixed-design PyTorch MLP on the same grouped split."""
import numpy as np
import pandas as pd

from src.common import FEATURES, MODELS, SEED, parquet, save
from src.ml_extensions import load_split
from src.ml_models import preprocessing
from src.model_evaluation import regression


def analyze():
    x,tr,te,folds=load_split()
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        return save("torch_runtime",pd.DataFrame([{"status":"unavailable","reason":str(exc)}]))
    torch.set_num_threads(2)
    y=x.jaccard.to_numpy()
    spec="basic+tfidf+topic+pair+sbert"
    def fit(train,test,seed):
        torch.manual_seed(seed)
        prep=preprocessing(x,spec)
        a=torch.tensor(prep.fit_transform(x.iloc[train]),dtype=torch.float32)
        b=torch.tensor(y[train],dtype=torch.float32).reshape(-1,1)
        z=torch.tensor(prep.transform(x.iloc[test]),dtype=torch.float32)
        net=nn.Sequential(nn.Linear(a.shape[1],64),nn.ReLU(),nn.Dropout(.1),
                          nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1),nn.Sigmoid())
        optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015)
        for _ in range(22):
            for ids in torch.randperm(len(a)).split(192):
                optim.zero_grad()
                loss=nn.functional.mse_loss(net(a[ids]),b[ids])
                loss.backward();optim.step()
        net.eval()
        with torch.no_grad():p=net(z).flatten().numpy()
        return p,net,prep
    results=[]
    for i,(left,right) in enumerate(folds,1):
        p,_,_=fit(tr[left],tr[right],SEED+i)
        results.append(dict(partition="training_cv",fold=i,rows=len(right),**regression(y[tr[right]],p)))
    p,net,prep=fit(tr,te,SEED)
    results.append(dict(partition="holdout",fold=0,rows=len(te),**regression(y[te],p)))
    torch.save(net.state_dict(),MODELS/"pytorch_mlp_weights.pt")
    import joblib
    joblib.dump(prep,MODELS/"pytorch_mlp_preprocessing.joblib",compress=2)
    parquet(FEATURES,"pytorch_test_predictions",x.iloc[te][["query_id","pair"]].assign(observed=y[te],predicted=p))
    return save("pytorch_extension",pd.DataFrame(results))
