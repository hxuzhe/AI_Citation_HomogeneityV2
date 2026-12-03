"""Bipartite citation network, projections and weighted communities."""
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,triu
from sklearn.cluster import SpectralClustering
from threadpoolctl import threadpool_limits

from src.common import DATA, INTERIM, MODELS, SEED, frame, save


@threadpool_limits.wrap(limits=3)
def analyze():
    c=frame(INTERIM,"cleaned_citations").query("flagged and valid_domain")
    edges=c.groupby(["platform","source_domain"]).agg(answer_incidence=("answer_id","nunique"),citation_occurrences=("citation_id","size")).reset_index()
    g=nx.Graph()
    for r in edges.itertuples(index=False):
        a,d=f"platform:{r.platform}",f"domain:{r.source_domain}"
        g.add_node(a,bipartite=0,kind="assistant")
        g.add_node(d,bipartite=1,kind="domain")
        g.add_edge(a,d,weight=r.answer_incidence,answer_incidence=r.answer_incidence,citation_occurrences=r.citation_occurrences)
    engines=sorted(n for n,d in g.nodes(data=True) if d["bipartite"]==0)
    domains=sorted(set(g)-set(engines))
    binary=g.copy(); nx.set_edge_attributes(binary,1,"weight")
    occurrence=g.copy(); nx.set_edge_attributes(occurrence,nx.get_edge_attributes(g,"citation_occurrences"),"weight")
    for name,graph in (("weighted",g),("binary",binary),("occurrence",occurrence)):
        nx.write_graphml(graph,MODELS/f"network_{name}.graphml")
    save("network_edges",edges)
    assert sum(g.degree(a,weight="weight") for a in engines)==edges.answer_incidence.sum()
    degree=nx.bipartite.degree_centrality(binary,engines)
    sample=min(600,len(g))
    between=nx.betweenness_centrality(binary,k=sample,seed=SEED)
    by_signature={}
    close={}
    for n in binary:
        sig=(binary.nodes[n]["bipartite"],tuple(sorted(binary.neighbors(n)))) if n not in engines else (0,n)
        if sig not in by_signature:
            by_signature[sig]=nx.closeness_centrality(binary,u=n)
        close[n]=by_signature[sig]
    ev=nx.eigenvector_centrality(binary,max_iter=1000) if nx.is_connected(binary) else {}
    stats=[dict(node=n,kind=g.nodes[n]["kind"],degree=g.degree(n),weighted_degree=g.degree(n,weight="weight"),
                degree_centrality=degree[n],betweenness=between[n],closeness=close[n],eigenvector=ev.get(n,np.nan)) for n in g]
    central=save("network_centrality",pd.DataFrame(stats).sort_values(["kind","betweenness","weighted_degree"],ascending=[True,False,False]))
    inventory=pd.DataFrame([dict(nodes=len(g),assistants=len(engines),domains=len(domains),edges=g.number_of_edges(),
                                 density=nx.bipartite.density(g,engines),components=nx.number_connected_components(g),
                                 betweenness_sample=sample)])
    save("network_inventory",inventory)
    save("network_components",pd.DataFrame({"size":sorted(map(len,nx.connected_components(g)),reverse=True)}))
    save("network_degree_distribution",central.groupby(["kind","degree"]).size().rename("nodes").reset_index())
    proj=nx.bipartite.weighted_projected_graph(binary,engines)
    nx.write_graphml(proj,MODELS/"assistant_projection.graphml")
    save("network_assistant_projection",pd.DataFrame([(a[9:],b[9:],w) for a,b,w in proj.edges(data="weight")],
                                                     columns=["platform_a","platform_b","shared_domains"]))
    # The sparse incidence matrix is an exact representation of the complete projection.
    from scipy.sparse import save_npz
    all_m=nx.bipartite.biadjacency_matrix(binary,row_order=domains,column_order=engines)
    save_npz(MODELS/"domain_projection_incidence.npz",all_m)
    pd.Series(domains).to_csv(MODELS/"projection_domain_order.csv",index=False,header=["domain_node"])
    pd.Series(engines).to_csv(MODELS/"projection_assistant_order.csv",index=False,header=["assistant_node"])
    top=central.query("kind=='domain'").nlargest(150,"weighted_degree").node.tolist()
    m=nx.bipartite.biadjacency_matrix(binary,row_order=top,column_order=engines)
    z=triu(m@m.T,k=1).tocoo()
    domain_proj=pd.DataFrame({"domain_a":np.array(top)[z.row],"domain_b":np.array(top)[z.col],"shared_engines":z.data})
    save("network_domain_projection_core",domain_proj)
    parts={"Louvain":nx.community.louvain_communities(g,weight="weight",seed=SEED)}
    nodes=list(g)
    mat=csr_matrix(nx.to_scipy_sparse_array(g,nodelist=nodes,dtype=float))
    mat.indices=mat.indices.astype("int32"); mat.indptr=mat.indptr.astype("int32")
    labels=SpectralClustering(n_clusters=len(engines),affinity="precomputed",random_state=SEED).fit_predict(mat)
    parts["Spectral"]=[set(np.asarray(nodes)[labels==i]) for i in np.unique(labels)]
    errors=[]
    try:
        import igraph as ig
        import leidenalg
        ix=dict(zip(nodes,range(len(nodes))))
        converted=ig.Graph(n=len(nodes),edges=[(ix[a],ix[b]) for a,b in g.edges()])
        weights=[w for _,_,w in g.edges(data="weight")]
        parts["Greedy"]=[{nodes[i] for i in group} for group in converted.community_fastgreedy(weights=weights).as_clustering()]
        parts["Leiden"]=[{nodes[i] for i in group} for group in leidenalg.find_partition(converted,
                                            leidenalg.ModularityVertexPartition,weights=weights,seed=SEED)]
    except ImportError as exc:
        errors.append(("Leiden",str(exc)))
    stats=[]; membership=[]
    for method,groups in parts.items():
        quality=nx.community.modularity(g,groups,weight="weight")
        ordered=sorted(groups,key=lambda x:(-len(x),min(x)))
        for i,group in enumerate(ordered):
            leader=sorted(group-set(engines),key=lambda n:(-g.degree(n,weight="weight"),n))[:7]
            stats.append(dict(method=method,community=i,communities=len(groups),modularity=quality,size=len(group),
                              platforms=", ".join(n[9:] for n in sorted(group & set(engines))),domains=", ".join(n[7:] for n in leader)))
            membership.extend((method,i,n) for n in sorted(group))
    save("network_community_membership",pd.DataFrame(membership,columns=["method","community","node"]))
    save("network_communities",pd.DataFrame(stats))
    save("network_runtime_notes",pd.DataFrame(errors,columns=["method","message"]))
    return inventory
