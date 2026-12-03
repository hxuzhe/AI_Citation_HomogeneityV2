"""Cluster query-platform observations on marked source portfolios."""
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.sparse import csr_matrix
from scipy.spatial.distance import squareform
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score, silhouette_samples)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from src.common import CONFIG, DATA, FEATURES, MODELS, SEED, frame, parquet, save


@threadpool_limits.wrap(limits=3)
def analyze():
    q=frame(DATA,"query_assistant_domain_panel").query("cited == 1").copy()
    q["obs"]=list(zip(q.query_id,q.platform))
    obs=pd.Index(q.obs.drop_duplicates())
    domains=pd.Index(sorted(q.domain.unique()))
    x=csr_matrix((q.citation_count.to_numpy(dtype=float),(obs.get_indexer(q.obs),domains.get_indexer(q.domain))),
                 shape=(len(obs),len(domains)))
    binary=x.copy(); binary.data[:]=1.
    xforms={"binary":binary,"frequency":normalize(x),"tfidf":TfidfTransformer().fit_transform(x)}
    z={}; reducers={}
    for name,matrix in xforms.items():
        svd=TruncatedSVD(n_components=42,random_state=SEED)
        z[name]=normalize(svd.fit_transform(matrix)); reducers[name]=svd
    n=len(obs)
    sample=np.sort(np.random.default_rng(SEED).choice(n,min(n,CONFIG["max_dense_cluster_rows"]),replace=False))
    full=np.arange(n); main=z["tfidf"]
    bi=binary[sample]
    inter=(bi @ bi.T).toarray()
    count=bi.sum(1).A1
    d=1-inter/(count[:,None]+count[None,:]-inter)
    np.fill_diagonal(d,0)
    identity=pd.DataFrame(list(obs),columns=["query_id","platform"]).merge(frame(FEATURES,"query_features")[["query_id","topic"]],
                                                                       on="query_id",how="left",validate="many_to_one")
    assert len(identity)==len(obs)
    outcomes=[]; notes=[]; kmeans={}
    def trial(method,param,model,values,indices,precomputed=False):
        try:
            with warnings.catch_warnings(record=True) as warn:
                warnings.simplefilter("always")
                label=model.fit_predict(values)
            for w in warn:
                notes.append((method,param,str(w.message)))
        except (ValueError,RuntimeError) as exc:
            notes.append((method,param,str(exc)));return None
        good=label>=0; k=len(np.unique(label[good])); selection=np.flatnonzero(good)
        if len(selection)>900:
            selection=np.random.default_rng(SEED).choice(selection,900,replace=False)
        row={"method":method,"specification":param,"observations":len(label),"clusters":k,"noise":int((~good).sum())}
        if 1 < len(np.unique(label[selection])) < len(selection):
            t=values[np.ix_(selection,selection)] if precomputed else values[selection]
            row["silhouette"]=silhouette_score(t,label[selection],metric="precomputed" if precomputed else "euclidean")
            if not precomputed:
                row["calinski_harabasz"]=calinski_harabasz_score(values[good],label[good])
                row["davies_bouldin"]=davies_bouldin_score(values[good],label[good])
            actual=identity.topic.iloc[indices].to_numpy()[good]
            row["topic_ari"]=adjusted_rand_score(actual,label[good])
            row["topic_nmi"]=normalized_mutual_info_score(actual,label[good])
        if method=="KMeans": row["inertia"]=model.inertia_
        outcomes.append(row)
        return label
    for name,values in z.items():
        for k in CONFIG["cluster_k"]:
            model=KMeans(n_clusters=k,n_init=10,random_state=SEED)
            label=trial("KMeans",f"{name}; k={k}",model,values,full)
            if name=="tfidf" and label is not None: kmeans[k]=(model,label)
    for k in CONFIG["cluster_k"]:
        trial("Ward",f"tfidf SVD sample; k={k}",AgglomerativeClustering(n_clusters=k),main[sample],sample)
        for method in ("average","complete"):
            trial(method,f"binary Jaccard sample; k={k}",AgglomerativeClustering(n_clusters=k,metric="precomputed",linkage=method),d,sample,True)
        trial("GMM",f"tfidf SVD; k={k}",GaussianMixture(n_components=k,covariance_type="diag",random_state=SEED,n_init=2),main,full)
        if k in (2,4,6,8,10):
            trial("Spectral",f"tfidf SVD sample; k={k}",SpectralClustering(n_clusters=k,affinity="rbf",gamma=3,
                  random_state=SEED),main[sample],sample)
    for eps in (.15,.28,.43,.62):
        for m in (5,12,24):
            trial("DBSCAN",f"tfidf SVD; eps={eps}; min={m}",DBSCAN(eps=eps,min_samples=m,n_jobs=2),main,full)
    try:
        from hdbscan import HDBSCAN
        for m in (10,20,40): trial("HDBSCAN",f"tfidf SVD sample; m={m}",HDBSCAN(min_cluster_size=m),main[sample],sample)
    except ImportError as exc:
        notes.append(("HDBSCAN","optional",str(exc)))
    table=save("clustering_evaluation",pd.DataFrame(outcomes))
    winner=table.loc[table.method.eq("KMeans")&table.specification.str.startswith("tfidf")].sort_values("silhouette",ascending=False).iloc[0]
    k=int(winner.clusters)
    model,labels=kmeans[k]
    keyed=identity.assign(cluster=labels)
    parquet(FEATURES,"query_platform_clusters",keyed)
    joblib.dump({"domain_order":domains.tolist(),"reducer":reducers["tfidf"],"model":model,
                 "tfidf_transformer":TfidfTransformer().fit(x)},MODELS/"citation_clustering.joblib",compress=2)
    save("cluster_selection",pd.DataFrame([winner]))
    save("cluster_topics",pd.crosstab(keyed.cluster,keyed.topic).reset_index())
    save("cluster_platforms",pd.crosstab(keyed.cluster,keyed.platform).reset_index())
    profiles=[]
    for i in range(k):
        avg=np.asarray(x[labels==i].sum(0)).ravel()
        idx=avg.argsort()[-20:][::-1]
        profiles.extend((i,rank,domains[j],avg[j]) for rank,j in enumerate(idx,1))
    save("cluster_top_domains",pd.DataFrame(profiles,columns=["cluster","rank","domain","citations"]))
    view=keyed.iloc[sample].reset_index(drop=True)
    coords={"pca":PCA(n_components=2,random_state=SEED).fit_transform(main[sample]),
            "svd":main[sample,:2],"tsne":TSNE(n_components=2,random_state=SEED,perplexity=35).fit_transform(main[sample])}
    try:
        from umap import UMAP
        coords["umap"]=UMAP(n_components=2,random_state=SEED,n_jobs=1).fit_transform(main[sample])
    except (ImportError,ValueError,RuntimeError) as exc:
        notes.append(("UMAP","optional",str(exc)))
    for name,position in coords.items(): view[f"{name}_x"],view[f"{name}_y"]=position.T
    view["silhouette"]=silhouette_samples(main[sample],labels[sample])
    save("cluster_coordinates",view)
    np.save(MODELS/"jaccard_dendrogram.npy",linkage(squareform(d,checks=False),method="average"))
    save("clustering_runtime_notes",pd.DataFrame(notes,columns=["method","specification","message"]))
    stability=[]
    for seed in (SEED,SEED+1,SEED+2,SEED+3):
        lab=KMeans(n_clusters=k,n_init=10,random_state=seed).fit_predict(main)
        stability.append((seed,adjusted_rand_score(labels,lab)))
    save("clustering_stability",pd.DataFrame(stability,columns=["seed","ari_vs_main"]))
    return table
