"""Evaluation functions for held-out predictions."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, explained_variance_score,
    f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score)


def regression(y,p):
    mse=mean_squared_error(y,p)
    return {"mae":mean_absolute_error(y,p),"mse":mse,"rmse":np.sqrt(mse),"r2":r2_score(y,p),
            "explained_variance":explained_variance_score(y,p)}


def classification(y,p):
    pred=p>=0.5
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),
                roc_auc=roc_auc_score(y,p) if len(np.unique(y))==2 else np.nan,
                pr_auc=average_precision_score(y,p),tn=tn,fp=fp,fn=fn,tp=tp)
