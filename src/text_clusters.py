"""Compare descriptive NLP and citation-portfolio representations."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import LatentDirichletAllocation, NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
from scipy.spatial.distance import pdist, squareform

from src.data import DERIVED, SEED, save


def topic_coherence(binary, words):
    x=binary[:,words].astype(np.float64)
    x.data[:]=1
    joint=(x.T @ x).toarray()
    i,j=np.triu_indices(len(words),1)
    pxy=joint[i,j]/x.shape[0]
    pxpy=joint.diagonal()[i]*joint.diagonal()[j]/x.shape[0]**2
    valid=(pxy>0)&(pxy<1)&(pxpy>0)
    result=np.full(len(pxy),-1.)
    result[valid]=np.log(pxy[valid]/pxpy[valid])/-np.log(pxy[valid])
    return result.mean()


def text():
    q=pd.read_parquet(DERIVED/"queries.parquet")
    texts=q.normalized
    rows=[]
    for name, args in [
        ("word_unigram",dict(ngram_range=(1,1),stop_words="english")),
        ("word_bigram",dict(ngram_range=(2,2),stop_words="english")),
        ("word_unigram_bigram",dict(ngram_range=(1,2),stop_words="english")),
        ("char_3_5",dict(analyzer="char_wb",ngram_range=(3,5))),
    ]:
        x=TfidfVectorizer(min_df=2,max_features=12000,**args).fit_transform(texts)
        for dim in (50,100,200,300):
            if dim>=min(x.shape):continue
            model=TruncatedSVD(dim,n_iter=3,random_state=SEED)
            model.fit(x)
            rows.append((name,dim,x.shape[1],model.explained_variance_ratio_.sum()))
    save("tfidf_svd_grid",pd.DataFrame(rows,columns=["representation","dimensions","terms","variance"]))
    vector=CountVectorizer(min_df=3,max_features=5000,stop_words="english")
    count=vector.fit_transform(texts)
    terms=vector.get_feature_names_out()
    tfidf=TfidfTransformer().fit_transform(count)
    svd=TruncatedSVD(45,random_state=SEED).fit_transform(tfidf)
    reports,words,assign=[],[],[]
    for method in ("LDA","NMF","KMeans"):
        for k in (4,6,8,10,12,15):
            if method=="LDA":
                model=LatentDirichletAllocation(k,max_iter=8,learning_method="batch",n_jobs=2,random_state=SEED)
                labels=model.fit_transform(count).argmax(1)
                weights=model.components_
            elif method=="NMF":
                model=NMF(k,max_iter=150,init="nndsvda",random_state=SEED)
                labels=model.fit_transform(tfidf).argmax(1)
                weights=model.components_
            else:
                labels=KMeans(k,n_init=10,random_state=SEED).fit_predict(svd)
                weights=np.vstack([np.asarray(tfidf[labels==j].mean(0)).ravel() for j in range(k)])
            coherence=[]
            for label, weight in enumerate(weights):
                indices=weight.argsort()[-10:][::-1]
                quality=topic_coherence(count,indices)
                coherence.append(quality)
                words.append((method,k,label,int(np.sum(labels==label)),quality,", ".join(terms[indices])))
            silhouette=silhouette_score(svd,labels,sample_size=800,random_state=SEED)
            reports.append((method,k,silhouette,np.mean(coherence)))
            assign.append(pd.DataFrame({"method":method,"k":k,"query_id":q.query_id,"label":labels}))
    save("topic_models_grid",pd.DataFrame(reports,columns=["method","topics","silhouette","mean_npmi"]))
    save("topic_models_keywords",pd.DataFrame(words,columns=["method","k","topic","queries","npmi","words"]))
    pd.concat(assign).to_parquet(DERIVED/"topic_model_assignments.parquet",index=False)
    embeddings=DERIVED/"question_embeddings.npy"
    if embeddings.is_file():
        v=np.load(embeddings)
        reduced=PCA(n_components=40,random_state=SEED).fit_transform(v)
        labels=KMeans(12,n_init=10,random_state=SEED).fit_predict(reduced)
        pd.DataFrame(reduced).assign(query_id=q.query_id,semantic_cluster=labels).to_parquet(
            DERIVED/"semantic_projection.parquet",index=False)
        # Save the complete query cosine matrix locally using float32.
        np.save(DERIVED/"semantic_similarity.npy",cosine_similarity(v).astype("float32",copy=False))
    print("Text and topic grids complete",flush=True)


def portfolios():
    citations=pd.read_parquet(DERIVED/"links.parquet").query("marked").dropna(subset=["registered_domain"])
    a=pd.read_parquet(DERIVED/"answers.parquet").set_index("answer_id")
    incidence=citations.groupby(["answer_id","registered_domain"]).size().rename("frequency").reset_index()
    row, ids=pd.factorize(incidence.answer_id,sort=True)
    col=pd.factorize(incidence.registered_domain,sort=True)[0]
    x=csr_matrix((incidence.frequency.to_numpy(float),(row,col)))
    sample=np.random.default_rng(SEED).choice(x.shape[0],size=min(950,x.shape[0]),replace=False)
    ix=a.loc[ids[sample],["platform","topic"]]
    rows=[]
    labels={}
    coords=[]
    issues=[]
    for spec, input_matrix in [("binary",x.sign()),("frequency",x),("tfidf",TfidfTransformer().fit_transform(x))]:
        z=normalize(TruncatedSVD(36,random_state=SEED).fit_transform(input_matrix))[sample]
        for k in (2,3,4,5,6,8,10):
            fit=KMeans(k,n_init=12,random_state=SEED).fit(z)
            score(rows,spec,"KMeans",k,z,fit.labels_,ix.platform,objective=fit.inertia_)
            if spec=="tfidf":labels[k]=fit.labels_
        if spec!="tfidf":continue
        for k in (3,5,8):
            for name, est in [
                ("Ward",AgglomerativeClustering(k,linkage="ward")),
                ("GMM",GaussianMixture(k,covariance_type="diag",random_state=SEED)),
                ("Spectral",SpectralClustering(k,affinity="nearest_neighbors",n_neighbors=20,random_state=SEED)),
            ]:
                score(rows,spec,name,k,z,est.fit_predict(z),ix.platform)
        try:
            from hdbscan import HDBSCAN
            for n in (12,24,40):
                score(rows,spec,"HDBSCAN",n,z,HDBSCAN(min_cluster_size=n).fit_predict(z),ix.platform)
        except (ImportError,TypeError,ValueError) as error:
            issues.append(("HDBSCAN",str(error)))
        # Evaluate Jaccard algorithms in their own precomputed metric space.
        distances=squareform(pdist(x[sample].toarray()>0,metric="jaccard"))
        for linkage in ("average","complete"):
            for k in (3,5,8):
                est=AgglomerativeClustering(k,metric="precomputed",linkage=linkage)
                score(rows,"binary",linkage+"_Jaccard",k,z,est.fit_predict(distances),ix.platform,distances)
        best=max(labels,key=lambda k:silhouette_score(z,labels[k]))
        embedding={"PCA":PCA(n_components=2).fit_transform(z),
                   "t-SNE":TSNE(n_components=2,max_iter=650,random_state=SEED).fit_transform(z)}
        try:
            from umap import UMAP
            embedding["UMAP"]=UMAP(n_components=2,n_neighbors=18,random_state=SEED,n_jobs=1).fit_transform(z)
        except (ImportError,RuntimeError,TypeError) as error:
            issues.append(("UMAP",str(error)))
        for method, v in embedding.items():
            coords.append(pd.DataFrame({"method":method,"x":v[:,0],"y":v[:,1],"cluster":labels[best],
                                        "answer_id":ix.index,"platform":ix.platform.to_numpy(),"topic":ix.topic.to_numpy()}))
        joblib.dump(KMeans(best,n_init=12,random_state=SEED).fit(z),Path("outputs/models/portfolio_kmeans_sample.joblib"))
    save("portfolio_algorithms",pd.DataFrame(rows,columns=["features","method","parameter","rows","clusters","noise",
         "silhouette","calinski_harabasz","davies_bouldin","platform_ari","platform_nmi","objective"]))
    save("portfolio_coordinates",pd.concat(coords,ignore_index=True))
    points=coords[0]
    save("portfolio_topic_profile",points.groupby(["cluster","topic"]).size().rename("answers").reset_index())
    if issues:save("portfolio_dependencies",pd.DataFrame(issues,columns=["method","reason"]))
    print("Portfolio algorithms complete",flush=True)


def score(output, features, method, setting, z, labels, platforms, distances=None, objective=None):
    keep=labels>=0
    k=len(set(labels[keep]))
    sil,ch,db=np.nan,np.nan,np.nan
    if 1<k<sum(keep):
        if distances is not None:
            sil=silhouette_score(distances[np.ix_(keep,keep)],labels[keep],metric="precomputed")
        else:
            sil=silhouette_score(z[keep],labels[keep])
            ch=calinski_harabasz_score(z[keep],labels[keep])
            db=davies_bouldin_score(z[keep],labels[keep])
    ari=adjusted_rand_score(platforms[keep],labels[keep]) if sum(keep)>1 else np.nan
    nmi=normalized_mutual_info_score(platforms[keep],labels[keep]) if sum(keep)>1 else np.nan
    output.append((features,method,setting,len(labels),k,sum(~keep),sil,ch,db,ari,nmi,objective))
