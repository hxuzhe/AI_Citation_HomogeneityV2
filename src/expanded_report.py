"""Render the coverage section and the expanded experiment appendix."""
from pathlib import Path

import networkx as nx
import numpy as np
from matplotlib.ticker import PercentFormatter


def coverage_section(read, fig, export, table, figure, labels):
    curve=read("coverage_curve")
    primary=curve.query("scenario=='marked_domain' and cohort=='same_all_platforms'").sort_values("assistants")
    one,two,three,five=[primary.set_index("assistants").loc[k] for k in (1,2,3,5)]
    f,a=fig("distinct_coverage","How many distinct sources are added by asking another assistant?",
            "Assistants asked","Mean distinct registered domains")
    a.plot(primary.assistants,primary.mean_union,"o-",color="#135e75",label="Total distinct sources")
    a.fill_between(primary.assistants,primary.lo,primary.hi,color="#135e75",alpha=.15,label="95% family bootstrap interval")
    a.bar(primary.assistants,primary.mean_added,color="#dac396",width=.32,label="Marginal gain")
    a.set_xticks(primary.assistants)
    a.set_ylim(bottom=0)
    a.legend()
    export(f,"distinct_coverage")
    steps=table(["已问平台数","题目数","平均不同域名数","平均新增","新增 95% 区间","本步零新增"],
                [(r.assistants,r.queries,f"{r.mean_union:.2f}",f"{r.mean_added:.2f}",
                  f"[{r.added_lo:.2f}, {r.added_hi:.2f}]",f"{r.zero_added:.1%}" if r.assistants>1 else "—")
                 for r in primary.itertuples()])
    ranks=read("coverage_combinations").query("scenario=='marked_domain' and cohort=='same_all_platforms' and assistants==2")
    low,high=ranks.sort_values("mean").iloc[[0,-1]].itertuples(index=False)
    def name(value):
        return " + ".join(labels[p] for p in value.split("+"))
    direction=read("coverage_direction").query("scenario=='marked_domain'")
    pivot=direction.pivot(index="first",columns="added_platform",values="mean_added")
    f,a=fig("directional_coverage","Added sources depend on which assistant you ask first",
            "Second assistant","First assistant",(8,5.7))
    image=a.imshow(pivot,cmap="YlGnBu",vmin=0)
    a.grid(False)
    a.set_xticks(range(len(pivot.columns)),[labels[p] for p in pivot.columns],rotation=24,ha="right")
    a.set_yticks(range(len(pivot.index)),[labels[p] for p in pivot.index])
    for i in range(len(pivot)):
        for j in range(len(pivot.columns)):
            v=pivot.iloc[i,j]
            if np.isfinite(v):
                a.text(j,i,f"{v:.1f}",ha="center",va="center",color="white" if v>pivot.max().max()*.63 else "#202020")
    f.colorbar(image,ax=a,label="Mean additional registered domains")
    export(f,"directional_coverage")
    sensitivity=curve.query("cohort=='same_all_platforms' and assistants==available").copy()
    sensitivity_rows=table(["口径","平台数","题目数","全组合平均来源","最后一步平均新增","最后一步零新增"],
                           [(dict(marked_domain="标记注册域名",marked_url="标记 URL",
                                  remove_top10="剔除前十大域名",all_captured_links="六平台抓取链接")[r.scenario],
                             r.assistants,r.queries,f"{r.mean_union:.2f}",f"{r.mean_added:.2f}",f"{r.zero_added:.1%}")
                            for r in sensitivity.itertuples()])
    return [
        "## 三、每多问一个 AI，实际多看到了多少来源",
        "",
        f"在五个平台都留下至少一条标记域名的 {int(one.queries)} 道题里，随机选一个平台平均得到 {one.mean_union:.1f} 个不同域名，选两个得到 {two.mean_union:.1f} 个，选三个得到 {three.mean_union:.1f} 个，全问得到 {five.mean_union:.1f} 个。第二个平台平均增加 {two.mean_added:.1f} 个，第五个平台增加 {five.mean_added:.1f} 个。覆盖增加和引用趋同可以同时出现。",
        "",
        "对每道题枚举所有等规模的平台组合，每种组合权重相同，再对相同一批题取平均。每一步的边际增量等于把任意一个平台加到较小组合时平均新增的去重来源数。零新增比例按同一题的所有起始组合和可加入平台等权计算。区间按问题族抽样，保留相似题的相关性。若某个平台没有抓取到回答，该题无法进入全平台共同样本。结论对应共同样本的实际来源覆盖。",
        "",
        steps,
        "",
        figure("distinct_coverage","共同题目上从一个到五个平台的来源覆盖和逐步增量",
               "覆盖曲线　蓝线读累计独立域名数，浅带读 95% 区间，棕柱读这一轮多问一个平台的平均新增。","coverage_curve"),
        f"同样只问两个平台，在这批共同题上，平均覆盖最高的组合是 {name(high.combination)}（{high.mean:.1f} 个域名），最低的是 {name(low.combination)}（{low.mean:.1f} 个）。这是对样本中全部组合的描述性排名。读取下图时先定位已经使用的平台，再横向比较第二个平台。",
        "",
        figure("directional_coverage","已经使用一个平台时，另一个平台平均新增的域名",
               "方向性增量　每一格从行平台出发，加入列平台。两个方向的新增数可以不同，因为起点已经覆盖的来源数量不同。","coverage_direction"),
        "覆盖口径也会影响实际要复核的工作量。具体 URL 把同一网站的多篇文章分开，剔除头部域名检验新增覆盖是否依赖热门网站。六平台抓取口径还包括没有明确标记的链接。各口径由于可用来源条件而改变共同题的数量，下表的横向差别同时反映样本变化。",
        "",
        sensitivity_rows,
        "",
        "同域名可能对应不同文献，多个域名也可能转载同一份内容。覆盖衡量的是可追查的地址数量。若用于关键决策，仍需追查原文判断证据是否独立。 [全部组合排序](../tables/coverage_combinations.csv) · [主题内覆盖](../tables/coverage_by_topic.csv)",
        "",
    ]


def experiment_appendix(read, fig, export, table, figure, labels):
    metrics=read("similarity_metrics")
    for metric,title in [("jaccard","Jaccard"),("cosine","Cosine"),("weighted_jaccard","Weighted Jaccard")]:
        names=sorted(set(metrics.platform_a)|set(metrics.platform_b))
        z=np.full((len(names),len(names)),np.nan)
        for r in metrics.itertuples():
            i,j=names.index(r.platform_a),names.index(r.platform_b)
            z[i,j]=z[j,i]=getattr(r,metric+"_mean")
        f,a=fig("similarity_"+metric,"Mean "+title+" on jointly citing questions","Platform","Platform",(7,5))
        im=a.imshow(z,cmap="YlGnBu",vmin=0,vmax=np.nanmax(z)*1.07)
        a.grid(False)
        a.set_xticks(range(len(names)),[labels[k] for k in names],rotation=25,ha="right")
        a.set_yticks(range(len(names)),[labels[k] for k in names])
        for i,j in np.ndindex(z.shape):
            if np.isfinite(z[i,j]):
                a.text(j,i,f"{z[i,j]:.2f}",ha="center",va="center",color="white" if z[i,j]>.66*np.nanmax(z) else "black")
        f.colorbar(im,ax=a,label="Mean similarity")
        export(f,"similarity_"+metric)
    f,a=fig("concentration_intervals","Within-answer domain concentration","Mean HHI across answers","Platform",(7.5,4.4))
    val=read("concentration_answer_ci").query("metric=='hhi'").sort_values("mean")
    a.errorbar(val["mean"],val.platform.map(labels),xerr=[val["mean"]-val.lo,val.hi-val["mean"]],fmt="o",color="#135e75")
    a.xaxis.set_major_formatter(PercentFormatter(1))
    export(f,"concentration_intervals")
    f,a=fig("concentration_lorenz","How evenly are citations distributed across domains?",
            "Cumulative proportion of domains","Cumulative answer–domain incidence")
    edges=read("network_edge_weights")
    for platform,g in edges.groupby("platform"):
        v=np.sort(g.answer_weight.to_numpy())
        a.plot(np.arange(len(v)+1)/len(v),np.r_[0,np.cumsum(v)/v.sum()],label=labels[platform])
    a.plot([0,1],[0,1],ls="--",color="#777",label="Equal shares")
    a.xaxis.set_major_formatter(PercentFormatter(1))
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend()
    export(f,"concentration_lorenz")
    f,a=fig("citation_embeddings","Different two-dimensional views of the same source portfolios",size=(10,4.9))
    a.remove()
    f.suptitle("Different two-dimensional views of the same source portfolios")
    xyz=read("portfolio_coordinates")
    axes=f.subplots(1,xyz.method.nunique(),squeeze=False)[0]
    for ax,(name,points) in zip(axes,xyz.groupby("method",sort=False)):
        ax.scatter(points.x,points.y,c=points.cluster,cmap="tab10",s=8,alpha=.52)
        ax.set(title=name,xticks=[],yticks=[])
    export(f,"citation_embeddings")
    partial=read("overlap_pdp")
    f,a=fig("overlap_pdp","How the chosen model responds to question length",
            "Question length (training-standardized units)","Mean predicted Jaccard")
    p=partial.query("feature=='characters'")
    a.plot(p.standardized_value,p["mean"],"o-",color="#135e75")
    export(f,"overlap_pdp")
    core=edges.groupby("registered_domain").answer_weight.sum().sort_values(ascending=False).head(24).index.to_list()
    network=nx.Graph()
    pl=sorted(edges.platform.unique())
    network.add_nodes_from(pl+core)
    for r in edges.loc[edges.registered_domain.isin(core)].itertuples():
        network.add_edge(r.platform,r.registered_domain,weight=r.answer_weight)
    position={**{p:(0,i*23/(len(pl)-1)) for i,p in enumerate(pl)},
              **{d:(1,i) for i,d in enumerate(core)}}
    f,a=fig("network_core_map","Which platforms cite the most frequent domains?",size=(8,7.4))
    nx.draw_networkx_edges(network,position,edge_color="#7094a1",alpha=.29,width=[
        .25+np.log1p(v["weight"])/2 for _,_,v in network.edges(data=True)],ax=a)
    nx.draw_networkx_nodes(network,position,nodelist=pl,node_color="#135e75",node_size=95,ax=a)
    nx.draw_networkx_nodes(network,position,nodelist=core,node_color="#b07924",node_size=27,ax=a)
    for p in pl:
        a.text(-.04,position[p][1],labels[p],ha="right",va="center",fontsize=9)
    for d in core:
        a.text(1.04,position[d][1],d,ha="left",va="center",fontsize=7)
    a.set_xlim(-.35,1.46)
    a.set_ylim(-1,24)
    a.axis("off")
    export(f,"network_core_map")
    cv=read("overlap_regression_cv")
    best=cv.iloc[0].model
    result=read("overlap_regression_test")
    results=result.query("predictions=='raw'").set_index("model").loc[list(cv.model)].reset_index()
    f,a=fig("overlap_regression","Forecasting the amount of citation overlap","RMSE on isolated question families","Model",(8,7.0))
    g=results.sort_values("rmse",ascending=False)
    a.barh(g.model,g.rmse,color=["#135e75" if p==best else "#a9c2ce" for p in g.model])
    a.set_xlim(g.rmse.min()*.94,g.rmse.max()*1.02)
    export(f,"overlap_regression")
    summary=results.set_index("model")
    classifier=read("overlap_classification").iloc[0]
    ablation=read("overlap_ablation").sort_values("cv_rmse").iloc[0]
    lines=[
        "## 扩展实验　集中度、相似度、文本、机器学习与网络",
        "",
        "### 平台内的集中和平台间的相似",
        "",
        "通用表分别报告平台、主题、题目和单条回答层次。对于一条回答，域名去重后每个来源权重相同，HHI 等于来源数倒数。回答内补充口径用同域名的不同规范 URL 次数作为权重，衡量一条回答的引文是否集中到同一家网站。配对检验只比较相同题目，并对整组问题族翻转差值。秩检验用每个问题族只贡献一条记录的独立子样本作为辅助。",
        "",
        figure("concentration_intervals","同一回答内部域名集中度的分组区间",
               "回答内集中度　点为平台的回答均值，线为问题族自助抽样区间。","concentration_answer_ci"),
        figure("concentration_lorenz","不同平台的引用份额如何累积",
               "洛伦兹曲线　从低频域名向高频域名累计。曲线越远离对角线，累计引用分布越不均。","network_edge_weights"),
        "多种重叠指标从不同角度回答同一个问题。Jaccard 把每个域名只计一次。余弦相似度比较 URL 记录频次的方向。加权 Jaccard 用各域名较小的记录数之和除以较大记录数之和。矩阵都在同一平台对双方具有来源的题目上计算。 [重叠系数与样本量](../tables/similarity_metrics.csv) · [主题差异检验](../tables/topic_overlap_omnibus.csv) · [配对集中度检验](../tables/concentration_paired_tests.csv) · [按样本与头部网站复算](../tables/overlap_robustness_grid.csv)",
        "",
    ]
    for metric,title in [("jaccard","Jaccard"),("cosine","余弦相似度"),("weighted_jaccard","加权 Jaccard")]:
        lines.extend([figure("similarity_"+metric,title+" 平台矩阵",
                             title+" 矩阵　色块越深，表示这一口径下的平均相似度越高。","similarity_metrics"),""])
    lines.extend([
        "### 用提问文本预测相似度",
        "",
        f"使用正文已定义的同题 Jaccard 作为目标。模型只读问题文本和平台组合，在三个训练折内比较参数，独立留出集有 {int(summary.loc[best,'rows']):,} 条题目–平台对，不让同一问题族跨越训练和测试。按训练折 RMSE 选出 {best}，测试 RMSE 为 {summary.loc[best,'rmse']:.3f}，R² 为 {summary.loc[best,'r2']:.3f}；均值基准的 RMSE 为 {summary.loc['Dummy','rmse']:.3f}。各模型的原始预测与截断结果同时提供。",
        "",
        figure("overlap_regression","同一留出题上的回归模型误差",
               f"回归误差对比　横轴从近于最小误差的位置开始，柱越短越好。深色标出训练折选出的 {best}。","overlap_regression_test"),
        f"高同质化分类用训练数据上四分位数设阈值（{classifier.training_cutoff:.3f}），留出集的正例率为 {classifier.test_positive_share:.1%}。按训练折 AP 选择的 {classifier.model} 测试 AP 为 {classifier.pr_auc:.3f}。消融实验中按训练折误差排名第一的输入组为 {ablation.features}。主题迁移用描述性主题划分评估组别，预测输入的主题模型仍在训练折内学习。",
        "",
        "[参数搜索](../tables/overlap_regression_search.csv) · [分类与混淆矩阵](../tables/overlap_classification.csv) · [特征消融](../tables/overlap_ablation.csv) · [跨配对、平台和主题留出](../tables/overlap_transfer.csv) · [随机种子及分折检验](../tables/overlap_split_robustness.csv) · [置换重要性](../tables/overlap_importance.csv) · [偏依赖](../tables/overlap_pdp.csv)",
        "",
        figure("overlap_pdp","改变问题字符数时模型的平均预测",
               "偏依赖　固定各留出样本的其他列，再改变字符数，看模型平均预测怎么变化。组合后的特征可能偏离真实问题的分布。","overlap_pdp"),
        "### 主题、回答组合与网络结构",
        "",
        "主题比较在 4 至 15 个主题的网格上使用三种方法。主题词的一致性用其共同出现程度衡量，轮廓系数衡量同一组的问题在语义空间里是否比组间更接近。来源组合聚类对比二元、频次与 TF-IDF 表示，并在固定子样本上比较不同距离和算法。平台名称只用于事后比较聚类构成。全网络保留平台–域名边；域名投影取事件数排在前 75 位的节点，避免满图中同平台连边淹没信息。",
        "",
        figure("citation_embeddings","多个降维方法下的同一批来源组合",
               "降维对照　每个点是一题一平台。颜色沿用同一套 K-means 标签。三个面板可用来检查二维展示对表示方法的敏感度。","portfolio_coordinates"),
        figure("network_core_map","平台和高频网站之间的二部网络",
               "核心来源网络　左侧是助手，右侧是按标记引用事件数排在前 24 位的域名。线越粗，表示同一平台引用这个域名的回答次数越多。","network_edge_weights"),
        "[主题词与组别](../tables/topic_models_keywords.csv) · [主题模型评价](../tables/topic_models_grid.csv) · [TF-IDF 维度比较](../tables/tfidf_svd_grid.csv) · [聚类算法评价](../tables/portfolio_algorithms.csv) · [网络中心性](../tables/network_centrality.csv) · [社区算法对照](../tables/network_community_comparison.csv) · [平台投影](../tables/network_platform_projection.csv) · [域名投影](../tables/network_domain_core.csv)",
        "",
    ])
    if Path("outputs/tables/overlap_shap.csv").is_file():
        lines.extend(["Tree、Linear 和小样本 Kernel 三种 SHAP 对照列出预测贡献。Kernel 仅用少量背景及解释样本探索。 [重叠回归归因](../tables/overlap_shap.csv)",""])
    return lines
