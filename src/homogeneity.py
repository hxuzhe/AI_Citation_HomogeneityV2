"""Build same-question overlap, two conditional nulls, and portfolio diagnostics."""
from itertools import combinations
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from src.data import DERIVED, SEED, save

N_PERM = 499
N_BOOT = 999


def bundles(c, unit):
    return c.dropna(subset=[unit]).groupby("answer_id")[unit].agg(set).to_dict()


def matrices(links, left, right):
    ids = np.r_[left,right]
    domain_map = {site:i for i,site in enumerate(sorted(set().union(*(links.get(k,set()) for k in ids))))}
    rows, cols = zip(*((i,domain_map[d]) for i,k in enumerate(ids) for d in links.get(k,set())))
    matrix=csr_matrix((np.ones(len(rows),np.int16),(rows,cols)),shape=(len(ids),len(domain_map)))
    return matrix[:len(left)],matrix[len(left):]


def overlap(x,y):
    left,right=x.getnnz(1),y.getnnz(1)
    intersection=np.asarray(x.multiply(y).sum(1)).ravel()
    union=left+right-intersection
    j=np.divide(intersection,union,out=np.full(len(union),np.nan),where=union>0)
    return j,intersection,union,left,right


def resample_ci(values,family,rng):
    z=pd.DataFrame({"y":values,"family":family}).dropna().groupby("family").y.agg(["sum","count"]).to_numpy()
    if len(z)<2:return (np.nan,np.nan)
    estimates=[]
    for start in range(0,N_BOOT,40):
        ids=rng.integers(0,len(z),size=(min(40,N_BOOT-start),len(z)))
        estimates.extend(z[ids,0].sum(1)/z[ids,1].sum(1))
    return np.quantile(estimates,[.025,.975])


def null(x,y,topic,sizes,actual,family,rng):
    # Randomize both response panels independently inside the same blocks.
    # Exact-size blocks preserve every question's two source counts and the complete
    # platform-specific domain frequency margins within the paired support.
    rows=[]
    for design in ("topic","topic_exact_size"):
        def blocks(n):
            return [np.asarray(v) for v in pd.DataFrame({"topic":topic,"size":n if design.endswith("size") else 0})
                    .groupby(["topic","size"]).indices.values() if len(v)>1]
        groups_x,groups_y=blocks(sizes[0]),blocks(sizes[1])
        mobile_x=set(np.concatenate(groups_x)) if groups_x else set()
        mobile_y=set(np.concatenate(groups_y)) if groups_y else set()
        expected=np.zeros(len(actual)); means=[]
        for _ in range(N_PERM):
            a=np.arange(len(actual));b=a.copy()
            for ix in groups_x:a[ix]=rng.permutation(ix)
            for ix in groups_y:b[ix]=rng.permutation(ix)
            draw=overlap(x[a],y[b])[0]
            expected+=draw/N_PERM
            means.append(draw.mean())
        observed=actual.mean(); nm=np.mean(means)
        lo,hi=resample_ci(actual-expected,family,rng)
        p=(1+np.sum(np.asarray(means)>=observed-1e-12))/(N_PERM+1)
        rows.append(dict(null=design,n=len(actual),families=len(set(family)),observed=observed,
                         null_mean=nm,excess=observed-nm,ci_low=lo,ci_high=hi,p_upper=p,
                         p_two_sided=min(1.0,2*min(p,(1+np.sum(np.asarray(means)<=observed+1e-12))/(N_PERM+1))),
                         null_q025=np.quantile(means,.025),null_q975=np.quantile(means,.975),
                         movable_share=len(mobile_x|mobile_y)/len(actual)))
    return rows


def pair_data(answers,links,scope,unit,rng,run_null=False):
    counts=answers.groupby("query_id").platform.nunique()
    pl=sorted(answers.platform.unique())
    stats=[]; info=[]; long=[]; topic_rows=[]
    for ea,eb in combinations(pl,2):
        a=answers.loc[answers.platform.eq(ea),["query_id","family","topic","answer_id"]]
        b=answers.loc[answers.platform.eq(eb),["query_id","answer_id"]]
        p=a.merge(b,on="query_id",suffixes=("_a","_b"),validate="one_to_one")
        if not any(i in links for i in np.r_[p.answer_id_a,p.answer_id_b]):continue
        x,y=matrices(links,p.answer_id_a,p.answer_id_b)
        j,inter,union,n_a,n_b=overlap(x,y)
        two=(n_a>0)&(n_b>0)
        p=p.assign(platform_a=ea,platform_b=eb,n_a=n_a,n_b=n_b,jaccard=j,intersection=inter,union=union)
        long.append(p)
        if run_null:
            for test in null(x[two],y[two],p.topic.to_numpy()[two],(n_a[two],n_b[two]),j[two],p.family.to_numpy()[two],rng):
                info.append(dict(platform_a=ea,platform_b=eb,**test))
            for topic,g in p.loc[two].groupby("topic"):
                topic_rows.append((ea,eb,topic,len(g),g.jaccard.mean()))
        for variant,mask in [("all_defined",union>0),("both_sources",two),
                             ("common_supported_platforms",two & p.query_id.map(counts).eq(len(pl)).to_numpy())]:
            vals=j[mask]
            stats.append(dict(platform_a=ea,platform_b=eb,scope=scope,unit=unit,sample=variant,
                              matched=len(p),valid=len(vals),both_empty=int((union==0).sum()),
                              one_empty=int(((n_a==0)^(n_b==0)).sum()),
                              mean=vals.mean() if len(vals) else np.nan,
                              median=np.median(vals) if len(vals) else np.nan,
                              mean_new_a_to_b=(n_b[mask]-inter[mask]).mean() if len(vals) else np.nan,
                              mean_new_b_to_a=(n_a[mask]-inter[mask]).mean() if len(vals) else np.nan))
    return pd.DataFrame(stats),pd.DataFrame(info),pd.concat(long,ignore_index=True),pd.DataFrame(topic_rows,columns=["platform_a","platform_b","topic","pairs","mean_jaccard"])


def holm(series):
    vals=series.to_numpy()
    ix=vals.argsort()
    result=np.empty(len(vals))
    result[ix]=np.minimum(np.maximum.accumulate(vals[ix]*np.arange(len(vals),0,-1)),1)
    return result


def portfolios(c):
    edge=c.drop_duplicates(["answer_id","registered_domain"]).groupby(["platform","registered_domain"]).size().rename("incidence").reset_index()
    g=nx.Graph()
    profiles=[]
    for plat,subset in edge.groupby("platform"):
        vector=np.sort(subset.incidence.to_numpy())[::-1]
        share=vector/vector.sum()
        entropy=-float(share@np.log(share))
        n=len(vector)
        profiles.append((plat,n,int(vector.sum()),float(share@share),entropy,np.exp(entropy),float(share[:10].sum()),
                         float((n+1-2*(np.arange(1,n+1)@share))/n)))
        for row in subset.itertuples():
            g.add_edge("platform:"+plat,"domain:"+row.registered_domain,weight=int(row.incidence))
    save("concentration",pd.DataFrame(profiles,columns=["platform","domains","incidence","hhi","entropy","effective_domains","top10","gini"]))
    save("network_edges",edge)
    top=edge.groupby("registered_domain").agg(platforms=("platform","nunique"),incidence=("incidence","sum")).reset_index()
    save("network_domains",top.sort_values(["platforms","incidence"],ascending=False))
    parts=nx.community.louvain_communities(g,weight="weight",seed=SEED)
    save("network_communities",pd.DataFrame([(i,len(nodes),", ".join(sorted(k[9:] for k in nodes if k.startswith("platform:"))))
                                            for i,nodes in enumerate(parts)],columns=["cluster","nodes","platforms"]))
    save("network_overview",pd.DataFrame([dict(nodes=len(g),edges=g.number_of_edges(),components=nx.number_connected_components(g),
                                               communities=len(parts),modularity=nx.community.modularity(g,parts,weight="weight"))]))
    out=Path("outputs/models");out.mkdir(exist_ok=True)
    nx.write_graphml(g,out/"citation_network.graphml")


def cluster(c):
    records=c.drop_duplicates(["answer_id","registered_domain"])[["answer_id","registered_domain","platform"]]
    answer_idx,answer_labels=pd.factorize(records.answer_id,sort=True)
    domain_idx=pd.factorize(records.registered_domain,sort=True)[0]
    x=csr_matrix((np.ones(len(records)),(answer_idx,domain_idx)))
    z=normalize(TruncatedSVD(32,random_state=SEED).fit_transform(TfidfTransformer().fit_transform(x)))
    grid=[]; labels={}
    for k in (3,5,8,10,12):
        lab=KMeans(k,n_init=10,random_state=SEED).fit_predict(z)
        labels[k]=lab
        grid.append((k,silhouette_score(z,lab,sample_size=min(900,len(z)),random_state=SEED)))
    table=save("cluster_grid",pd.DataFrame(grid,columns=["k","silhouette"]))
    best=int(table.loc[table.silhouette.idxmax(),"k"])
    chosen=labels[best]
    identity=records.drop_duplicates("answer_id").set_index("answer_id").loc[answer_labels,"platform"]
    save("cluster_platform",pd.crosstab(chosen,identity.to_numpy()).rename_axis("cluster").reset_index())
    coords=PCA(n_components=2,random_state=SEED).fit_transform(z)
    save("cluster_pca",pd.DataFrame(dict(pc1=coords[:,0],pc2=coords[:,1],cluster=chosen,platform=identity.to_numpy())))
    # Density methods use the same normalized TF-IDF/SVD geometry on a fixed sub-sample.
    sample=np.random.default_rng(SEED).choice(len(z),size=min(1600,len(z)),replace=False)
    z0=z[sample]
    diagnostics=[]
    for eps in (.22,.38,.56,.78):
        for minimum in (6,12,20):
            d=DBSCAN(eps=eps,min_samples=minimum,n_jobs=2).fit_predict(z0)
            keep=d>=0
            groups=len(set(d[keep]))
            value=silhouette_score(z0[keep],d[keep]) if 1<groups<keep.sum() else np.nan
            diagnostics.append((eps,minimum,len(d),groups,int((~keep).sum()),value))
    save("dbscan_grid",pd.DataFrame(diagnostics,columns=["eps","min_samples","rows","groups","noise","silhouette_non_noise"]))



def analyze():
    rng=np.random.default_rng(SEED)
    a=pd.read_parquet(DERIVED/"answers.parquet")
    c=pd.read_parquet(DERIVED/"links.parquet").dropna(subset=["registered_domain"])
    marked=c.loc[c.marked]
    aa=a.loc[a.platform.isin(marked.platform.unique())]
    primary,ni,l,t=pair_data(aa,bundles(marked,"registered_domain"),"marked","domain",rng,True)
    for _,ix in ni.groupby("null").groups.items():
        ni.loc[ix,"p_holm"]=holm(ni.loc[ix,"p_two_sided"])
    save("homogeneity_nulls",ni)
    save("topic_overlap",t)
    l.to_parquet(DERIVED/"pair_overlap.parquet",index=False)
    top=list(marked.drop_duplicates(["answer_id","registered_domain"]).registered_domain.value_counts().index)
    variants=[primary]
    for name,ans,data,unit in (("captured",a,c,"registered_domain"),("marked",aa,marked,"url"),
                              ("drop_top1",aa,marked[~marked.registered_domain.isin(top[:1])],"registered_domain"),
                              ("drop_top10",aa,marked[~marked.registered_domain.isin(top[:10])],"registered_domain")):
        variants.append(pair_data(ans,bundles(data,unit),name,"url" if unit=="url" else "domain",rng)[0])
    save("pair_sensitivity",pd.concat(variants,ignore_index=True))
    save("candidate_coverage_classes",primary.query("sample=='all_defined'")[["platform_a","platform_b","matched","valid","both_empty","one_empty"]])
    portfolios(marked)
    cluster(marked)
    print("Pair null comparisons",len(ni),flush=True)


if __name__=="__main__":
    analyze()
