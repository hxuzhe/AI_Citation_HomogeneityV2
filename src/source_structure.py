"""Concentration, complementary overlap metrics, and source-network structure."""
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from scipy.sparse.linalg import eigsh
from scipy.sparse import diags
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.data import DERIVED, RAW, SEED, save
from src.homogeneity import holm, resample_ci


def profile(counts):
    v = np.sort(np.asarray(counts, dtype=float))[::-1]
    n = len(v)
    p = v/v.sum()
    hhi = p @ p
    entropy = -p @ np.log(p)
    return (n, v.sum(), hhi, (hhi-1/n)/(1-1/n) if n > 1 else 1.,
            entropy, entropy/np.log(n) if n > 1 else 0., np.exp(entropy),
            (n+1-2*(np.arange(1,n+1) @ p))/n, *[p[:k].sum() for k in (5,10,20,50)])


METRICS = ["sources","events","hhi","normalized_hhi","entropy","normalized_entropy","effective_sources",
           "gini","top5","top10","top20","top50"]


def concentration(answers, citations):
    partitions = []
    for scope, unit, frame in (
        ("domain","registered_domain",citations.drop_duplicates(["answer_id","registered_domain"])),
        ("url","url",citations.dropna(subset=["url"]).drop_duplicates(["answer_id","url"])),
        ("raw_citation","registered_domain",citations),
        ("answer_url_within_domain","registered_domain",citations.drop_duplicates(["answer_id","url"])),
    ):
        for grain, groups in (("platform",["platform"]),("topic",["platform","topic"]),
                              ("answer",["platform","answer_id"]),("question",["platform","query_id"])):
            counts = frame.groupby(groups+[unit]).size()
            rows = []
            for key, vector in counts.groupby(level=list(range(len(groups))) if len(groups)>1 else 0):
                key = key if isinstance(key, tuple) else (key,)
                rows.append((*key,*profile(vector)))
            partitions.append(pd.DataFrame(rows, columns=groups+METRICS).assign(scope=scope,grain=grain))
    full = pd.concat(partitions, ignore_index=True)
    full.to_parquet(DERIVED/"concentration_panel.parquet", index=False)
    save("concentration_platform_full",full.query("grain=='platform'").drop(columns=["topic","answer_id","query_id"]))
    save("concentration_topic",full.query("grain=='topic'").drop(columns=["answer_id","query_id"]))
    point = full.query("grain=='answer' and scope=='answer_url_within_domain'").merge(
        answers[["answer_id","family","query_id"]], on="answer_id", suffixes=("_blank",""))
    rng = np.random.default_rng(SEED)
    rows = []
    for p, g in point.groupby("platform"):
        for metric in ("hhi","entropy","gini","top10"):
            lo, hi = resample_ci(g[metric], g.family, rng)
            rows.append((p, metric, len(g), g[metric].mean(), lo, hi))
    save("concentration_answer_ci", pd.DataFrame(rows,columns=["platform","metric","answers","mean","lo","hi"]))
    rows = []
    for a,b in combinations(sorted(point.platform.unique()),2):
        x=point.query("platform==@a").merge(point.query("platform==@b"),on=["query_id","family"],suffixes=("_a","_b"))
        for metric in ("hhi","entropy","gini"):
            d=x[f"{metric}_a"]-x[f"{metric}_b"]
            sums=x.assign(diff=d).groupby("family")["diff"].sum().to_numpy()
            tail=0
            for _ in range(499):
                tail += abs(sums @ rng.choice([-1,1],len(sums))) >= abs(sums.sum())-1e-12
            lo,hi=resample_ci(d,x.family,rng)
            rows.append((a,b,metric,len(x),len(sums),d.mean(),lo,hi,(tail+1)/500))
    tests = pd.DataFrame(rows,columns=["platform_a","platform_b","metric","pairs","families","difference","lo","hi","p"])
    tests["p_holm"]=holm(tests.p)
    save("concentration_paired_tests",tests)
    # Independent-sample rank tests are descriptive checks on mutually exclusive families.
    pool=point[["platform","family","hhi"]].sort_values(["family","platform"]).copy()
    pool=pool.sample(frac=1,random_state=SEED).drop_duplicates("family")
    vectors={p:g.hhi for p,g in pool.groupby("platform")}
    k=kruskal(*vectors.values())
    out=[("Kruskal-Wallis","all","",len(pool),k.statistic,k.pvalue,
          max(0,(k.statistic-len(vectors)+1)/(len(pool)-len(vectors))))]
    for a,b in combinations(vectors,2):
        x,y=vectors[a],vectors[b]
        u=mannwhitneyu(x,y)
        out.append(("Mann-Whitney",a,b,len(x)+len(y),u.statistic,u.pvalue,2*u.statistic/(len(x)*len(y))-1))
    rank = pd.DataFrame(out,columns=["test","platform_a","platform_b","families","statistic","p","effect"])
    rank["p_holm"]=holm(rank.p)
    save("concentration_rank_checks",rank)


def similarity(citations):
    pairs=pd.read_parquet(DERIVED/"pair_overlap.parquet")
    hist={k:g.registered_domain.value_counts().to_dict() for k,g in citations.groupby("answer_id")}
    rows=[]
    for r in pairs.query("n_a>0 and n_b>0").itertuples():
        a,b=hist[r.answer_id_a],hist[r.answer_id_b]
        common=a.keys() & b.keys()
        weighted=sum(min(a[d],b[d]) for d in common)
        cosine=sum(a[d]*b[d] for d in common)/np.sqrt(sum(i*i for i in a.values())*sum(i*i for i in b.values()))
        rows.append((r.query_id,r.family,r.topic,r.platform_a,r.platform_b,r.jaccard,cosine,
                     weighted/(sum(a.values())+sum(b.values())-weighted),len(common)/min(len(a),len(b))))
    metrics=["jaccard","cosine","weighted_jaccard","overlap"]
    frame=pd.DataFrame(rows,columns=["query_id","family","topic","platform_a","platform_b",*metrics])
    frame.to_parquet(DERIVED/"similarity_metrics_panel.parquet",index=False)
    for label, groups in [("similarity_metrics",["platform_a","platform_b"]),
                          ("similarity_topic_metrics",["platform_a","platform_b","topic"])]:
        g=frame.groupby(groups)[metrics].agg(["mean","median","size"])
        g.columns=["_".join(c) for c in g.columns]
        save(label,g.reset_index())
    return frame


def networks(citations):
    incidence=citations.drop_duplicates(["answer_id","registered_domain"])
    edge=incidence.groupby(["platform","registered_domain"]).size().rename("answer_weight").reset_index()
    raw=citations.groupby(["platform","registered_domain"]).size().rename("citation_weight").reset_index()
    edge=edge.merge(raw,validate="one_to_one")
    graph=nx.Graph()
    for row in edge.itertuples():
        p,d="P:"+row.platform,"D:"+row.registered_domain
        graph.add_node(p,kind="platform")
        graph.add_node(d,kind="domain")
        graph.add_edge(p,d,weight=int(row.answer_weight),raw_weight=int(row.citation_weight))
    platforms=sorted(n for n in graph if n.startswith("P:"))
    sites=sorted(set(graph)-set(platforms))
    degree=nx.bipartite.degree_centrality(graph,platforms)
    close=nx.bipartite.closeness_centrality(graph,platforms)
    between=nx.betweenness_centrality(graph,k=min(100,len(graph)),seed=SEED)
    eigen={}
    for nodes in nx.connected_components(graph):
        ordered=sorted(nodes)
        adjacency=nx.to_scipy_sparse_array(graph,nodelist=ordered,dtype=float,weight="weight")
        _,vectors=eigsh(adjacency,k=1,which="LA",v0=np.ones(len(nodes)))
        eigen.update(zip(ordered,np.abs(vectors[:,0])))
    centrality=pd.DataFrame([(n[2:],graph.nodes[n]["kind"],graph.degree(n),degree[n],
                             graph.degree(n,weight="weight"),between[n],close[n],eigen[n]) for n in graph],
                            columns=["node","kind","degree","bipartite_degree","weighted_degree",
                                     "betweenness_sampled","bipartite_closeness","weighted_eigenvector"])
    save("network_centrality",centrality.sort_values("weighted_degree",ascending=False))
    save("network_edge_weights",edge)
    save("domain_platform_coverage",centrality.query("kind=='domain'").groupby("degree").size()
         .rename("domains").reset_index())
    save("network_density",pd.DataFrame([{"density":nx.bipartite.density(graph,platforms),
             "components":nx.number_connected_components(graph),"platforms":len(platforms),"domains":len(sites)}]))
    pp=nx.bipartite.overlap_weighted_projected_graph(graph,platforms)
    save("network_platform_projection",pd.DataFrame([(a[2:],b[2:],v["weight"]) for a,b,v in pp.edges(data=True)],
         columns=["platform_a","platform_b","jaccard"]))
    store_core_projection(edge,centrality)
    methods={"Louvain":nx.community.louvain_communities(graph,weight="weight",seed=SEED)}
    ordered=platforms+sites
    adjacency=nx.to_scipy_sparse_array(graph,nodelist=ordered,dtype=float,weight="weight")
    scale=diags(np.asarray(adjacency.sum(axis=1)).ravel()**-.5)
    coordinates=normalize(TruncatedSVD(8,random_state=SEED).fit_transform(scale @ adjacency @ scale))
    spectral=[]
    for k in range(2,6):
        labels=KMeans(k,n_init=10,random_state=SEED).fit_predict(coordinates)
        groups=[{node for node, label in zip(ordered,labels) if label==j} for j in range(k)]
        spectral.append((nx.community.modularity(graph,groups,weight="weight"),groups))
    methods["Spectral"]=max(spectral,key=lambda t:t[0])[1]
    try:
        import igraph as ig
    except ImportError as error:
        save("community_availability",pd.DataFrame([("Greedy and Leiden",str(error))],columns=["method","reason"]))
    else:
        nodes=list(graph)
        index={n:i for i,n in enumerate(nodes)}
        igraph=ig.Graph(n=len(nodes),edges=[(index[a],index[b]) for a,b in graph.edges])
        weights=[v["weight"] for _,_,v in graph.edges(data=True)]
        greedy=igraph.community_fastgreedy(weights=weights).as_clustering()
        methods["Greedy"]=[{nodes[i] for i in group} for group in greedy]
        try:
            import leidenalg as la
        except ImportError as error:
            save("community_availability",pd.DataFrame([("Leiden",str(error))],columns=["method","reason"]))
        else:
            partition=la.find_partition(igraph,la.ModularityVertexPartition,weights=weights,seed=SEED)
            methods["Leiden"]=[{nodes[i] for i in group} for group in partition]
    rows=[]
    for method, groups in methods.items():
        modularity=nx.community.modularity(graph,groups,weight="weight")
        for i, group in enumerate(groups):
            domain=[n for n in group if n.startswith("D:")]
            leading=sorted(domain,key=lambda n:(-graph.degree(n,weight="weight"),n))[:5]
            rows.append((method,i,len(group),modularity,", ".join(sorted(n[2:] for n in group if n.startswith("P:"))),
                         ", ".join(n[2:] for n in leading)))
    save("network_community_comparison",pd.DataFrame(rows,columns=["method","community","nodes","modularity",
                                                                  "platforms","leading_domains"]))


def store_core_projection(edges, centrality):
    core=sorted(centrality.query("kind=='domain'").node.head(75))
    graph=nx.Graph()
    graph.add_nodes_from("D:"+s for s in core)
    for r in edges.loc[edges.registered_domain.isin(core)].itertuples():
        graph.add_edge("P:"+r.platform,"D:"+r.registered_domain)
    projected=nx.bipartite.weighted_projected_graph(graph,["D:"+s for s in core])
    save("network_domain_core",pd.DataFrame([(a[2:],b[2:],v["weight"]) for a,b,v in projected.edges(data=True)],
         columns=["domain_a","domain_b","shared_platforms"]))


def analyze():
    answers=pd.read_parquet(DERIVED/"answers.parquet")
    links=pd.read_parquet(DERIVED/"links.parquet")
    marked=links.query("marked").dropna(subset=["registered_domain"]).merge(
        answers[["answer_id","topic"]],on="answer_id",validate="many_to_one")
    concentration(answers,marked)
    similarity(marked)
    networks(marked)
    summary=[]
    for name in ("answers","citations","queries","serp","source_pages"):
        frame=pd.read_csv(RAW/f"{name}.csv",low_memory=False)
        cols=[c for c in frame if any(k in c.lower() for k in ("time","date")) and
              not pd.api.types.is_numeric_dtype(frame[c])]
        for field in cols:
            dates=pd.to_datetime(frame[field],errors="coerce",utc=True)
            if dates.notna().any():
                summary.append((name,field,int(dates.notna().sum()),str(dates.min()),str(dates.max())))
        frame.head(10).to_parquet(DERIVED/f"audit_preview_{name}.parquet",index=False)
    save("raw_time_ranges",pd.DataFrame(summary,columns=["file","field","parsed","start","end"]))
    print("Source structure, concentration inference and audit complete",flush=True)
