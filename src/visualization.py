"""Generate paired PNG and PDF research figures from saved experiment tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

from src.common import DATA, FEATURES, FIGURES, MODELS, SEED, frame, read

PALETTE={"ai_mode":"#345B85","chatgpt":"#248475","copilot":"#8C5264",
         "gemini":"#C38033","grok":"#6B5F9E","perplexity":"#3E889E"}


def figure(group,name,title,x=None,y=None,size=(8,4.8)):
    sns.set_theme(style="whitegrid",context="notebook")
    fig,ax=plt.subplots(figsize=size,layout="constrained")
    ax.set(title=title,xlabel=x,ylabel=y)
    return fig,ax


def export(fig,group,name):
    folder=FIGURES/group; folder.mkdir(exist_ok=True,parents=True)
    for ext in ("png","pdf"):fig.savefig(folder/f"{name}.{ext}",dpi=170)
    plt.close(fig)


def descriptive():
    p=read("platform_descriptives")
    for v,label in (("answers","Captured answers"),("marked_positive","Answers with marked registered domains"),("captured_rows","Captured link rows")):
        f,a=figure("eda",v,label,"Platform","Count")
        a.bar(p.platform,p[v],color=[PALETTE[e] for e in p.platform])
        export(f,"eda",v)
    coverage=read("query_coverage")
    f,a=figure("eda","query_coverage","Query coverage across platforms","Platform count","Questions")
    a.bar(coverage.covered_platforms,coverage.queries,color="#345B85")
    export(f,"eda","query_coverage")


def concentration():
    d=read("platform_concentration").query("scope=='marked' and unit=='source_domain' and grain=='answer_unique'")
    for v,label in (("hhi","HHI"),("normal_entropy","Normalized Shannon entropy"),("gini","Gini coefficient"),("effective_sources","Effective number of domains")):
        f,a=figure("concentration",v,f"{label} of marked sources","Platform",label)
        a.bar(d.platform,d[v],color=[PALETTE[e] for e in d.platform])
        export(f,"concentration",v)
    f,a=figure("concentration","top_k","Most cited domain share","Top K domains","Share of answer–domain events")
    for r in d.itertuples():
        a.plot([5,10,20,50],[r.top5,r.top10,r.top20,r.top50],marker="o",label=r.platform,color=PALETTE[r.platform])
    a.legend(); a.yaxis.set_major_formatter(PercentFormatter(1)); export(f,"concentration","top_k")
    l=read("lorenz_points")
    f,a=figure("concentration","lorenz","Lorenz curves for marked sources","Cumulative domain share","Cumulative citation-event share")
    for n,g in l.groupby("platform"):a.plot(g.domain_fraction,g.citation_fraction,label=n,color=PALETTE[n])
    a.plot([0,1],[0,1],color="grey",ls="--"); a.legend(); export(f,"concentration","lorenz")
    ranks=read("platform_domain_ranking")
    f,a=figure("concentration","long_tail","Rank and frequency of marked domains","Domain rank","Answer–domain events")
    for n,g in ranks.groupby("platform"):a.plot(np.arange(1,len(g)+1),g.frequency,label=n,color=PALETTE[n])
    a.set(xscale="log",yscale="log");a.legend();export(f,"concentration","long_tail")
    results=frame(DATA,"answer_concentration").query("scope=='marked' and grain=='citation_occurrence'").dropna(subset=["hhi"])
    f,a=figure("concentration","query_level_hhi","Within-answer HHI over marked citations","Platform","Within-answer HHI")
    sns.boxplot(results,x="platform",y="hhi",hue="platform",palette=PALETTE,legend=False,ax=a)
    export(f,"concentration","query_level_hhi")
    b=read("concentration_bootstrap")
    f,a=figure("concentration","bootstrap","Platform HHI with family-block bootstrap intervals","Platform","HHI")
    for i,r in enumerate(b.itertuples()):
        a.vlines(i,r.ci_low,r.ci_high,color=PALETTE[r.platform],lw=2)
        a.scatter(i,r.hhi,c=PALETTE[r.platform],zorder=3)
    a.set_xticks(range(len(b)),b.platform);export(f,"concentration","bootstrap")


def similarity():
    for metric,label in (("mean_jaccard","Mean Jaccard"),("median_jaccard","Median Jaccard"),
                         ("mean_cosine","Mean Cosine"),("mean_weighted_jaccard","Mean weighted Jaccard"),("pair_n","Valid pair count")):
        m=read(f"matrix_{metric}").set_index("platform")
        f,a=figure("similarity",metric,label+" by marked-citation platform pair")
        sns.heatmap(m,annot=True,fmt=".0f" if metric=="pair_n" else ".3f",cmap="Blues",ax=a,square=True)
        a.tick_params(axis="x",rotation=20);a.set(xlabel="Platform",ylabel="Platform")
        export(f,"similarity",metric)
    p=frame(DATA,"query_pair_similarity").assign(pair=lambda z:z.assistant_a+" + "+z.assistant_b)
    f,a=figure("similarity","pair_distributions","Distribution of same-query Jaccard","Jaccard","Platform pair",(8,6))
    sns.boxplot(p,x="jaccard",y="pair",ax=a,color="#5E8BB0",showfliers=False);export(f,"similarity","pair_distributions")
    t=read("pair_similarity_inference").assign(pair=lambda z:z.assistant_a+" + "+z.assistant_b).sort_values("estimate")
    f,a=figure("similarity","paired_intervals","Same-query Jaccard with family-bootstrap intervals","Mean Jaccard","Platform pair",(8,6))
    a.errorbar(t.estimate,t.pair,xerr=np.stack([t.estimate-t.ci_low,t.ci_high-t.estimate]).clip(0),fmt="o",capsize=3,c="#345B85")
    export(f,"similarity","paired_intervals")
    t=read("shared_domains").head(15).sort_values("answer_domain_count")
    f,a=figure("similarity","shared_domains","Leading registered domains across platforms","Answer–domain events","Domain",(8,6))
    a.barh(t.domain,t.answer_domain_count,color="#345B85");export(f,"similarity","shared_domains")
    t=read("query_domain_overlap")
    f,a=figure("similarity","shared_query_domains","Query–domain pairs by number of citing platforms","Citing platforms","Query–domain pairs")
    a.bar(t.platforms,t.query_domain_count,color="#345B85");export(f,"similarity","shared_query_domains")
    t=read("topic_pair_similarity").assign(pair=lambda z:z.assistant_a+" + "+z.assistant_b).pivot(index="topic",columns="pair",values="mean")
    f,a=figure("similarity","topics","Marked-domain Jaccard by topic and platform pair",size=(11,6.5))
    sns.heatmap(t,cmap="Blues",ax=a); a.tick_params(axis="x",rotation=45);export(f,"similarity","topics")


def clustering():
    coords=read("cluster_coordinates")
    d=read("clustering_evaluation")
    d=d.loc[d.method.eq("KMeans")&d.specification.str.startswith("tfidf")]
    for val,label in (("inertia","Inertia"),("silhouette","Silhouette")):
        f,a=figure("clustering",val,f"K-means grid: {label}","Clusters",label)
        a.plot(d.clusters,d[val],marker="o",color="#345B85");export(f,"clustering",val)
    for val,label in (("pca","PCA"),("svd","Truncated SVD"),("tsne","t-SNE"),("umap","UMAP")):
        if f"{val}_x" not in coords:continue
        f,a=figure("clustering",val,f"{label} of marked citation portfolios",f"{label} axis 1",f"{label} axis 2")
        sns.scatterplot(coords,x=f"{val}_x",y=f"{val}_y",hue=coords.cluster.astype(str),s=12,linewidth=0,alpha=.67,palette="tab10",ax=a)
        a.legend(title="Cluster",bbox_to_anchor=(1.01,1),loc="upper left");export(f,"clustering",val)
    f,a=figure("clustering","dendrogram","Average linkage on binary Jaccard distances","Truncated clusters","Jaccard distance")
    dendrogram(np.load(MODELS/"jaccard_dendrogram.npy"),truncate_mode="lastp",p=20,ax=a)
    export(f,"clustering","dendrogram")
    t=read("cluster_topics").set_index("cluster")
    f,a=figure("clustering","topic_profile","Descriptive topic shares across citation clusters")
    sns.heatmap(t.div(t.sum(1),axis=0),ax=a,cmap="Blues")
    export(f,"clustering","topic_profile")


def network():
    g=nx.read_graphml(MODELS/"network_weighted.graphml")
    ranks=read("network_centrality").query("kind=='domain'")
    eng=sorted(n for n,d in g.nodes(data=True) if d["kind"]=="assistant")
    nodes=sorted(set(g)-set(eng))
    top=ranks.nlargest(30,"weighted_degree").node.to_list()
    for selected,name,title in ((nodes,"full_bipartite","All marked-citation platform–domain edges"),
                                (top,"top30_bipartite","Marked citations to the top 30 domains")):
        sub=g.subgraph(eng+selected)
        pos={n:(0,y) for n,y in zip(eng,np.linspace(.1,.9,len(eng)))}
        pos.update({n:(1,y) for n,y in zip(selected,np.linspace(0,1,len(selected)))})
        f,a=figure("network",name,title,size=(9,6.3))
        nx.draw_networkx_edges(sub,pos,ax=a,alpha=.18 if len(selected)<40 else .022,width=.7)
        nx.draw_networkx_nodes(sub,pos,nodelist=eng,node_color=[PALETTE[n[9:]] for n in eng],ax=a,node_size=110)
        nx.draw_networkx_nodes(sub,pos,nodelist=selected,node_color="#248475",ax=a,node_size=15 if len(selected)<40 else .8)
        for n in eng+(selected if len(selected)<40 else []):
            a.annotate(n.split(":",1)[1],pos[n],xytext=(-7 if n in eng else 6,0),textcoords="offset points",
                       ha="right" if n in eng else "left",va="center",fontsize=8)
        a.axis("off");a.set_xlim(-.3,1.52);export(f,"network",name)
    assistant=nx.read_graphml(MODELS/"assistant_projection.graphml")
    f,a=figure("network","assistant_projection","Shared registered domains between platforms")
    loc=nx.circular_layout(sorted(assistant))
    nx.draw_networkx(assistant,loc,labels={n:n[9:] for n in assistant},node_size=2000,font_size=9,
                    node_color=[PALETTE[n[9:]] for n in assistant],font_color="white",ax=a)
    taken=[]
    for left,right,weight in sorted(assistant.edges(data="weight")):
        choices=[loc[left]+frac*(loc[right]-loc[left]) for frac in (.30,.40,.50,.60,.70)]
        def spacing(point):
            return min(np.linalg.norm(point-other) for other in [*loc.values(),*taken])
        pos=max(choices,key=spacing)
        taken.append(pos)
        a.text(*pos,str(weight),ha="center",va="center",fontsize=8,
               bbox=dict(facecolor="white",edgecolor="none",pad=1))
    a.axis("off");export(f,"network","assistant_projection")
    core=read("network_domain_projection_core")
    core=core.loc[core.domain_a.isin(top)&core.domain_b.isin(top)]
    sub=nx.from_pandas_edgelist(core,"domain_a","domain_b",edge_attr="shared_engines")
    f,a=figure("network","domain_projection","Shared-platform projection of the top domains",size=(9,6.8))
    loc=nx.circular_layout(sorted(sub))
    nx.draw_networkx_edges(sub,loc,alpha=.14,ax=a); nx.draw_networkx_nodes(sub,loc,node_size=24,node_color="#345B85",ax=a)
    nx.draw_networkx_labels(sub,{n:v*1.18 for n,v in loc.items()},labels={n:n[7:] for n in sub},font_size=7,ax=a)
    a.set(xlim=(-1.5,1.5),ylim=(-1.35,1.35));a.axis("off");export(f,"network","domain_projection")
    t=ranks.sort_values(["betweenness","weighted_degree"],ascending=False).head(14).sort_values("weighted_degree")
    f,a=figure("network","centrality","Citation frequency among centrality-leading domains","Answer–domain events","",size=(8,5.5))
    a.barh(t.node.str.removeprefix("domain:"),t.weighted_degree,color="#345B85");export(f,"network","centrality")
    labels=read("network_community_membership").query("method=='Louvain'").set_index("node").community
    sub=g.subgraph(eng+top)
    f,a=figure("network","communities","Louvain communities among platforms and leading domains")
    loc=nx.spring_layout(sub,seed=SEED,weight="weight")
    nx.draw_networkx(sub,loc,labels={n:n[9:] for n in eng},node_color=[plt.get_cmap("tab10")(labels[n]%10) for n in sub],
                     node_size=[1150 if n in eng else 70 for n in sub],font_size=8,alpha=.74,ax=a)
    a.axis("off");export(f,"network","communities")


def ml():
    r=read("regression_performance").sort_values("cv_rmse",ascending=False)
    f,a=figure("machine_learning","model_comparison","Grouped CV and independent-test regression error","RMSE","Model",(8,6.6))
    ys=np.arange(len(r));a.scatter(r.cv_rmse,ys,label="Training grouped CV",color="#345B85")
    a.scatter(r.raw_rmse,ys,label="Independent test",color="#C38033",marker="D")
    a.set_yticks(ys,r.model);a.legend();export(f,"machine_learning","model_comparison")
    from sklearn.metrics import precision_recall_curve,roc_curve
    d=frame(FEATURES,"classification_test_predictions")
    for label,curve,x,y in (("roc",roc_curve,"False positive rate","True positive rate"),
                           ("pr",precision_recall_curve,"Recall","Precision")):
        f,a=figure("machine_learning",label,f"Independent-test {label.upper()} curves",x,y,size=(8,5.7))
        for n,g in d.groupby("model"):
            v,w,_=curve(g.actual,g.score)
            if label=="pr":v,w=w,v
            a.plot(v,w,label=n,alpha=.8)
        a.legend(bbox_to_anchor=(1.01,1),loc="upper left");export(f,"machine_learning",label)
    t=read("classification_performance").sort_values("roc_auc",ascending=False).iloc[0]
    f,a=figure("machine_learning","confusion","Confusion matrix: "+t.model)
    sns.heatmap([[t.tn,t.fp],[t.fn,t.tp]],annot=True,fmt=".0f",cmap="Blues",ax=a,
                xticklabels=["Low","High"],yticklabels=["Low","High"])
    a.set(xlabel="Predicted class",ylabel="Actual class");export(f,"machine_learning","confusion")


def analyze():
    for step in (descriptive,concentration,similarity,clustering,network,ml):step()
    return "Figure files saved"
