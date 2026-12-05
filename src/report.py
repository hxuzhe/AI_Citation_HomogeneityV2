"""Render the complete research report and its source-linked graphics."""
from pathlib import Path
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from src.expanded_report import coverage_section, experiment_appendix

FIG=Path("outputs/figures")
TAB=Path("outputs/tables")
REPORT=Path("outputs/reports")
LABEL={"ai_mode":"Google AI Mode","chatgpt":"ChatGPT","copilot":"Copilot","gemini":"Gemini","grok":"Grok","perplexity":"Perplexity"}
COLORS=["#135e75","#b07924","#6a578e","#31684b","#8e4854","#537ca0"]


def read(name):
    return pd.read_csv(TAB/(name+".csv"))


def pairs(d):
    return d.platform_a.map(LABEL)+" / "+d.platform_b.map(LABEL)


def fig(name,title,x=None,y=None,size=(8,4.4)):
    plt.style.use("seaborn-v0_8-whitegrid")
    f,a=plt.subplots(figsize=size,layout="constrained")
    a.set(title=title,xlabel=x,ylabel=y)
    a.spines[["top","right"]].set_visible(False)
    return f,a


def export(f,name):
    for ext in ("png","pdf"):
        f.savefig(FIG/f"{name}.{ext}",dpi=170)
    plt.close(f)


def charts(strict,coverage,concentration,cv,transfer,winner,marked):
    f,a=fig("coverage","Captured answers and marked-domain coverage","Answers","Platform")
    ticks=np.arange(len(coverage))
    a.barh(ticks,coverage.answers,color="#dce7eb",label="Captured answers")
    a.barh(ticks,coverage.marked_answers,color="#135e75",label="At least one marked domain")
    a.set_yticks(ticks,coverage.platform.map(LABEL));a.invert_yaxis();a.legend()
    export(f,"coverage")
    f,a=fig("concentration","Frequency going to the ten most cited domains","Share of marked answer–domain events","Platform")
    value=concentration.sort_values("top10")
    a.barh(value.platform.map(LABEL),value.top10,color="#135e75")
    a.xaxis.set_major_formatter(PercentFormatter(1))
    export(f,"concentration")
    order=strict.sort_values("observed").reset_index(drop=True)
    f,a=fig("main_test","Same-question overlap versus an exact-size random benchmark","Mean Jaccard overlap","Platform pair",(8.6,6.0))
    for i,r in enumerate(order.itertuples()):
        a.plot([r.null_mean,r.observed],[i,i],color="#abbbc2",lw=2)
    y=np.arange(len(order))
    a.scatter(order.null_mean,y,c="#b07924",label="Random benchmark",zorder=3)
    a.scatter(order.observed,y,c="#135e75",label="Observed",zorder=3)
    a.set_yticks(y,pairs(order));a.set_xlim(left=0);a.legend()
    export(f,"main_test")
    f,a=fig("coverage_effect","Do empty source lists change observed overlap?","Mean Jaccard overlap","Platform pair",(8.6,6.0))
    all_rows=marked.query("sample=='all_defined'").set_index(["platform_a","platform_b"])
    rows=order.set_index(["platform_a","platform_b"])
    a.plot(all_rows.loc[rows.index,"mean"],y,'o',c="#b07924",label="At least one side has sources")
    a.plot(order.observed,y,'o',c="#135e75",label="Both sides have sources")
    a.set_yticks(y,pairs(order));a.set_xlim(left=0);a.legend()
    export(f,"coverage_effect")
    f,a=fig("candidate_selection","Citation prediction on unseen question families","Average precision","Model",(8.5,5.0))
    value=cv.sort_values("average_precision")
    tick=np.arange(len(value))
    a.barh(tick,value.average_precision,color=["#135e75" if n==winner else "#a9c2ce" for n in value.model])
    a.axvline(value.positive_rate.iloc[0],color="#b07924",ls="--",label="Positive share")
    a.set_yticks(tick,value.model);a.legend()
    export(f,"candidate_selection")
    order=[LABEL[p] for p in sorted(transfer.train_platform.unique())]
    g=transfer.assign(train=transfer.train_platform.map(LABEL),test=transfer.test_platform.map(LABEL))
    m=g.pivot(index="train",columns="test",values="transfer_ap_change").reindex(index=order,columns=order)
    f,a=fig("transfer","Transfer versus training on the target platform","Test platform","Training platform",(7.7,6.0))
    scale=max(.05,np.nanmax(np.abs(m.values)))
    im=a.imshow(m,cmap="RdBu",vmin=-scale,vmax=scale)
    a.grid(False);a.set_xticks(range(len(m)),m.columns,rotation=28,ha="right");a.set_yticks(range(len(m)),m.index)
    for i in range(len(m)):
        for j in range(len(m)):
            if np.isfinite(m.iloc[i,j]):a.text(j,i,f"{m.iloc[i,j]:+.3f}",ha="center",va="center",fontsize=9,color="white" if abs(m.iloc[i,j])>.65*scale else "#191919")
    f.colorbar(im,ax=a,label="Change in average precision")
    export(f,"transfer")
    f,a=fig("network","Leading domains cited on multiple platforms","Marked answer–domain events","Domain")
    net=read("network_domains").head(12).iloc[::-1]
    a.barh(net.registered_domain,net.incidence,color="#135e75")
    export(f,"network")
    f,a=fig("portfolio_pca","Question–platform source portfolios","First PCA axis","Second PCA axis")
    z=read("cluster_pca").sample(n=1500,random_state=5)
    for k,group in z.groupby("cluster"):a.scatter(group.pc1,group.pc2,s=10,alpha=.44,label=str(k))
    a.legend(title="K-means group",fontsize=7,ncol=2)
    export(f,"portfolio_pca")
    if (TAB/"selection_shap.csv").exists():
        f,a=fig("shap","Features with the largest model attributions","Mean absolute SHAP value","Feature")
        s=read("selection_shap").head(10).iloc[::-1]
        a.barh(s.feature,s.mean_absolute_shap,color="#135e75")
        export(f,"shap")


def table(headers,rows):
    row=lambda columns:"| "+" | ".join(str(c) for c in columns)+" |"
    return "\n".join([row(headers),row(["---"]*len(headers)),*(row(d) for d in rows)])


def figure(name,alt,caption,source):
    return f"![{alt}](../figures/{name}.png)\n\n**{caption}** [结果表](../tables/{source}.csv)\n"


def render():
    coverage=read("coverage")
    concentration=read("concentration")
    ni=read("homogeneity_nulls")
    strict=ni.query("null=='topic_exact_size'").copy().sort_values("observed",ascending=False)
    broad=ni.query("null=='topic'")
    summary=read("pair_sensitivity")
    marked=summary.query("scope=='marked' and unit=='domain'")
    model=read("selection_test")
    tr=read("platform_transfer")
    tr_other=tr.loc[tr.train_platform.ne(tr.test_platform)]
    m=json.loads(Path("outputs/logs/model_status.json").read_text(encoding="utf-8"))
    candidate=read("candidate_universe")
    heldout=read("selection_split").set_index("partition").loc["test"]
    q=read("integrity").iloc[0]
    crc=read("selection_conditional_test")
    old=read("supplement_overlap")
    deep=read("null_sensitivity")
    ranking=read("ranking_larger_pools")
    winner=m["winner"]; fit=model.query("model == @winner").iloc[0]; pop=model.query("model == 'Popularity'").iloc[0]
    conditional=crc.query("model==@winner and scope=='target_has_source'").iloc[0]
    best=strict.iloc[0]; biggest=strict.sort_values("excess",ascending=False).iloc[0]
    strongest=f"{LABEL[best.platform_a]} 与 {LABEL[best.platform_b]}"
    add_row=marked.query("sample=='both_sources'").set_index(["platform_a","platform_b"]).loc[(best.platform_a,best.platform_b)]
    beta=int((strict.excess.gt(0)&strict.p_holm.lt(.05)).sum())
    beta0=int((broad.excess.gt(0)&broad.p_holm.lt(.05)).sum())
    full=int(candidate.actual_marked_domains.sum())
    recovered=int(candidate.recoverable_domains.sum())
    article_sha=Path("data/raw/upstream_commit.txt").read_text().strip()
    cn=concentration.sort_values("hhi",ascending=False)
    main_coverage=read("coverage_curve").query("scenario=='marked_domain' and cohort=='same_all_platforms'").set_index("assistants")
    charts(strict,coverage,concentration,model,tr,winner,marked)
    t1=table(["平台","已捕获回答","抓取链接","标记链接","有标记域名的回答"],[
        (LABEL[r.platform],f"{r.answers:,}",f"{r.links:,}",f"{r.true_flags:,}",f"{r.marked_answers:.0f}") for r in coverage.itertuples()])
    t2=table(["平台组合","同题双边有来源","实际 Jaccard","严格随机基线","超额重叠","超额重叠 95% 区间","Holm 校正 p 值","可重排比例"],[
        (LABEL[r.platform_a]+"/"+LABEL[r.platform_b],f"{r.n:,}",f"{r.observed:.3f}",f"{r.null_mean:.3f}",
        f"{r.excess:+.3f}",f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]",f"{r.p_holm:.3f}",f"{r.movable_share:.0%}") for r in strict.itertuples()])
    t3=table(["模型","训练折 AP","测试 AP","测试 ROC-AUC","Hit@5"],[
        (r.model,f"{r.cv_ap:.3f}",f"{r.average_precision:.3f}",f"{r.roc_auc:.3f}",f"{r.hit_at_5:.3f}") for r in model.itertuples()])
    t4=table(["平台","域名数","HHI","有效来源数","前十份额"],[
        (LABEL[r.platform],f"{r.domains:,}",f"{r.hhi:.5f}",f"{r.effective_domains:.1f}",f"{r.top10:.1%}") for r in cn.itertuples()])
    t5=table(["预测样本","模型","测试配对","RMSE","决定系数"],[
        ("双方都有来源" if r.scope=="both_sources" else "全部可定义配对",r.model,r.test_rows,f"{r.rmse:.4f}",f"{r.r2:.3f}") for r in old.itertuples()])
    deeper=[]
    for label,key in [("五个平台同题均有标记来源","all_platforms_have_sources"),("剔除头部十域名","remove_top_ten"),("采用规范 URL","canonical_url")]:
        sample=deep.query("scenario==@key")
        deeper.append((label,len(sample),int((sample.excess.gt(0)&sample.p_holm.lt(.05)).sum()),
                       f"{sample.excess.min():+.3f} 至 {sample.excess.max():+.3f}",f"{sample.n.min():,}–{sample.n.max():,}"))
    t6=table(["稳健性口径","配对组数","显著超额组数","超额重叠范围","单组题目数"],deeper)
    rwin=ranking.query("model==@winner").iloc[0]
    rpop=ranking.query("model=='Popularity'").iloc[0]
    quality=read("network_overview").iloc[0]
    sbert="已运行" if m["sbert"]=="executed" else "本次环境未运行，保留 TF-IDF 方法"
    explanation="SHAP 解释已运行，附录图展示模型依赖的主要特征。" if m["shap"]=="executed" else "以留出集的分组置换重要性解释模型。"
    lines=[
        "# 兼听则明：向多个AI提问真的提高信息覆盖度了吗？",
        "",
        "生成式 AI 搜索中的算法同质化与信息集中 · 基于 AI Citation Patterns",
        "",
        "## 一、项目目的",
        "",
        "把一条关键判断写进报告前，你换了两个 AI 助手，希望找到更多证据。三个回答给出的语气可能都很肯定，但如果链接来自同一批网站，你实际增加了多少可核查的来源？本项目从这个决策出发，研究三件事：同题引用有多像，超过共同主题和热门网站能解释的重叠有多少，以及平台是否仍保有各自的引用偏好。",
        "",
        f"在五个平台都有标记引用的 {int(main_coverage.loc[1,'queries'])} 道共同题上，平均覆盖从问一个平台的 {main_coverage.loc[1,'mean_union']:.1f} 个域名增加到问五个平台的 {main_coverage.loc[5,'mean_union']:.1f} 个。越往后，新增越少。同题之间也存在趋同，{beta}/{len(strict)} 个平台组合的引用重叠高于保留主题、来源数和网站引用频次的随机基线。域名数衡量可追查的来源范围，独立证据仍需核验。 [覆盖曲线](../tables/coverage_curve.csv) · [同题检验](../tables/homogeneity_nulls.csv)",
        "",
        "## 二、数据如何收集，又怎样变成可比较的记录",
        "",
        f"唯一研究数据源为 AI Citation Patterns 的固定提交（{article_sha[:12]}），共 {int(q.questions):,} 道题、{int(q.answers):,} 条已捕获回答和 {int(q.raw_links):,} 条抓取链接。时间覆盖 {q.start_utc[:10]} 单日。用快照标识、平台、原题和国家字段将链接匹配回回答，全部 {int(q.matched_link_rows):,} 行匹配成功，每条回答的链接数量与发布数据一致。 [原始仓库](https://github.com/danishashko/ai-citation-patterns) · [文件与哈希](../../data/source_manifest.csv) · [联结对账](../tables/integrity.csv)",
        "",
        "表 1 用来判断平台之间能比什么。应同时读“已捕获回答”和“有标记域名的回答”两列。明确标记引用的主口径反映发布方记录的可观察标记。",
        "",
        t1,
        "",
        "Perplexity 的所有链接标记均为 False。公开解析脚本在原记录缺少 cited 字段时也赋 False，因此无法把这个值统一解释成“页面上没有展示引文”，因此五平台标记数据用来做主检验，六平台全部抓取链接另作对照。未采集的平台回答属于缺失。已采集但没有标记来源是可观察到的另一种状态。",
        "",
        "图 1 先看有多少回答可供分析，再看其中有多少留下了可比引用。两条柱子相差大时，比较引用重叠尤其需要限定样本。",
        "",
        figure("coverage","各平台已捕获回答和带标记注册域名的回答","图 1　浅色为捕获回答数，深色为其中有标记域名的回答数。Perplexity 的深色为零只表示这次公开标记。","coverage"),
        *coverage_section(read,fig,export,table,figure,LABEL),
        "## 四、为什么多问几个平台仍会遇到同一批网站",
        "",
        "### 4.1 平台内的来源集中",
        "",
        "同一回答重复出现同一注册域名只计一次。HHI 把各域名的引用份额平方后相加，因此更看重头部来源。熵的指数把实际的长尾分布换算成等份额的网站数量。Gini 描述各网站之间引用次数的差距。本文同时给出更直观的前十大域名份额。",
        "",
        t4,
        "",
        "图 2 用来比较一小批热门网站在各平台引用分配中的分量。柱越长，头部十个来源占该平台的引用份额越大。",
        "",
        figure("concentration","前十域名占各平台标记引用的份额",f"图 2　横轴是各平台回答–域名事件的份额。HHI 排名首位是 {LABEL[cn.iloc[0].platform]}，其样本覆盖另见表 1。","concentration"),
        "### 4.2 同一道题的重叠及零值",
        "",
        "假设第一个平台引用 A、B，第二个平台引用 B、C。共同出现一个域名，两个回答共出现三个不同域名，重叠度为三分之一，第二个平台提供一个新增域名。这个例子是示意。正式分析的 Jaccard 采用相同规则。一方无来源时可计算零，双方无来源时分母为零。主推断使用双方至少一个标记来源的题目。",
        "",
        "图 3 说明这一限制为什么重要。每一行是同一平台组合，两个点展示不同的样本口径；点之间的距离表示覆盖如何影响报告中的重叠均值。",
        "",
        figure("coverage_effect","比较单边为空可能出现和双方有来源的重叠","图 3　横轴为同题平均 Jaccard。两种样本的差距不能解释为平台算法改变。","pair_sensitivity"),
        f"如果先看 {LABEL[best.platform_a]} 再看 {LABEL[best.platform_b]}，在该组合双方都有来源的题目里，第二个平台平均增加 {add_row.mean_new_a_to_b:.1f} 个不同注册域名；反过来顺序是 {add_row.mean_new_b_to_a:.1f} 个。这个量对调研流程更直观，仍需要人工确认网页是否提供独立证据。 [方向性增量](../tables/pair_sensitivity.csv)",
        "",
        "### 4.3 比随机基线高多少",
        "",
        "第一条基线在同一主题内打乱两个平台回答与问题的对应。第二条还要求每一次交换都发生在来源数完全相同的组内，所以每道题两边的来源数量、每个平台在题目块内的网站引用次数和主题都保留。两条基线各用 499 次重排。严格基线会锁住较稀少的回答类型，表中给出仍能参与重排的题目比例。区间用识别出的问题族做 999 次自助重复抽样。检验按各基线的所有平台组合做 Holm 校正。",
        "",
        t2,
        "",
        f"主题基线下有 {beta0}/{len(broad)} 组显著超额重叠，严格基线下为 {beta}/{len(strict)}。样本中的最大超额重叠是 {LABEL[biggest.platform_a]} 与 {LABEL[biggest.platform_b]}，差值 {biggest.excess:+.3f}。差值仍可能来自题目相关的内容供给或共同搜索基础设施，研究无法识别内部算法是否相同。",
        "",
        "图 4 是研究的主要证据。每一行的橙点表示按主题、回答来源数量和平台域名频次重排得到的平均重叠，蓝点表示实测。点的位置体现绝对重叠，点之间的距离体现超额重叠。",
        "",
        figure("main_test","实际同题重叠与严格随机基线","图 4　横轴为平均 Jaccard。先看两点差距，再结合表 2 的样本数与可重排比例。","homogeneity_nulls"),
        "下面再用相同严格基线复算，依次统一为五平台都留有标记来源的同一批题、删除十个热门域名、改用 URL。这样可以检查超额重叠是否由比较题目变化或域名合并产生。",
        "",
        t6,
        "",
        "六平台全部抓取链接与单边为空的敏感性结果另列。 [超额重叠复算](../tables/null_sensitivity.csv) · [其他口径明细](../tables/pair_sensitivity.csv)",
        "",
        "## 五、机器学习：来源选择能预测吗，平台偏好能迁移吗",
        "",
        f"主任务是给定题目、平台和候选域名，预测目标平台会不会引用。先从其他平台对该题的标记引用中形成名单，再用目标平台的记录给名单中的网站标注。目标平台独家引用的网站不会进入该名单，全样本候选名单只覆盖 {recovered:,}/{full:,} 个已知标记回答–域名事件（{recovered/full:.1%}）。这是互相可见候选集合中的预测。实际应用需要先取得至少一个其他平台的候选来源。 [逐平台候选覆盖](../tables/candidate_universe.csv)",
        "",
        f"按问题族划分训练和留出集，留出集有 {int(heldout.queries):,} 道题和 {int(heldout.rows):,} 个候选记录。网站流行度仅从训练数据获得，训练内特征还扣除了本行所属问题族。文本表示比较 TF-IDF 与 SBERT（{sbert}）。分类器按三折分组训练的平均精确率选择，测试集独立。Hit@5 只在候选内至少含一个正例的题目–平台组统计，反映已经有机会命中时的排序能力。 [划分结果](../tables/selection_split.csv) · [文本消融](../tables/text_ablation.csv)",
        "",
        t3,
        "",
        f"以训练折选出的 {winner} 为例，测试 AP 为 {fit.average_precision:.3f}，全局流行度基准为 {pop.average_precision:.3f}。只看目标平台有标记来源的候选时，AP 为 {conditional.average_precision:.3f}。两批样本的正例率不同，差值需要结合同样本基准理解。{explanation} [子样本模型结果](../tables/selection_conditional_test.csv) · [分组置换重要性](../tables/selection_permutation.csv)",
        "",
        f"有些题目总共只有五个或更少的候选，命中前五的门槛很低。只看候选超过五个且名单里有真正例的目标回答，{winner} 的 Hit@5 为 {rwin.hit_at_5:.1%}，流行度为 {rpop.hit_at_5:.1%}。该结果更接近人工只复核五个来源的选择。 [较大候选集排序](../tables/ranking_larger_pools.csv)",
        "",
        "图 5 用于判断模型能否比简单流行度规则更擅长把正例排到前面。虚线是留出集的正例比例，主模型由训练折选定。",
        "",
        figure("candidate_selection","不同分类模型在相同留出集上的平均精确率","图 5　柱长为测试 AP，越长表示正例在候选排序中越靠前。","selection_test"),
        f"迁移实验排除训练和测试目标作为候选提供方，比较在同一批测试候选上的跨平台与本平台训练表现。{len(tr_other)} 个方向中，{int(tr_other.transfer_ap_change.lt(-1e-9).sum())} 个方向的测试 AP 低于同候选、本平台训练的模型。迁移能力同时与平台偏好、可用训练样本和标记口径有关。",
        "",
        "图 6 用来识别哪些平台能借用其他平台学到的规律。每格都用相同的目标平台测试候选作比较，蓝色和红色表示差值的方向。",
        "",
        figure("transfer","跨平台和本平台训练在相同目标集上的 AP 差值","图 6　行是训练平台，列是测试平台。负数表示迁移表现低于直接在目标平台数据上训练。","platform_transfer"),
        "### 补充：能预测同题重叠程度吗",
        "",
        "以下回归以题目–平台对为单位。它分别用全部可定义配对及双方有标记来源的配对拟合模型。按平台对平均值是比全样本均值更有针对性的基准。",
        "",
        t5,
        "",
        *experiment_appendix(read,fig,export,table,figure,LABEL),
        "## 六、把结果变成调研与审计决策",
        "",
        "同题重叠检验说明，换一个平台仍可能遇见共同来源。做调研时可以用平台补全候选材料，再追溯作者、文章和原始出处。要衡量新增证据，先对来源去重，再人工区分独立调查、转载和同一原始资料。",
        "",
        "采购团队可以拿同一组实际业务问题对比候选组合，记录每增加一个助手带来的新增可核查来源数和人工复核工时。已有主用平台时，先看方向性增量，再抽查新增来源是否能追到原始资料。平台管理者可以同时监测头部来源份额和主题内超额重叠。政策与审计团队可以要求披露模型版本、问答状态、候选链接与实际展示引文的定义，并用跨时间、同题共同样本复查差异。对算法共享、内容质量和竞争影响的判断分别需要机制、资料质量和市场证据。",
        "",
        "## 附录　来源偏好与实验诊断",
        "",
        f"二部网络观察了 {int(quality.nodes):,} 个平台与域名节点、{int(quality.edges):,} 条边，得到 {int(quality.communities)} 个模块度社区。边表示该平台曾引用该域名。图 A1 的用途是定位可能值得进一步核查的共同来源。",
        "",
        figure("network","在全部或多个平台出现的高频注册域名","图 A1　横轴为标记的回答–域名事件数。域名出现次数不代表证据质量。","network_domains"),
        "图 A2 用于查看引用组合是否形成较清晰的群。一个点代表一道题在一个平台的来源组合，颜色是 K-means 组别。二维坐标用于展示，组数依网格和轮廓系数解释。DBSCAN 提供密度聚类对照，噪点和非噪点轮廓分别列出。 [DBSCAN 网格](../tables/dbscan_grid.csv)",
        "",
        figure("portfolio_pca","引用组合的 PCA 展示及聚类","图 A2　标出前两个主成分。点相邻代表二维投影相近，模型在降维后的多维空间拟合。","cluster_grid"),
        "更详细的主题结果、模型评估和方法约定见项目材料。 [主题词](../tables/topics.csv) · [逐主题重叠](../tables/topic_overlap.csv) · [训练折模型评估](../tables/selection_cv.csv) · [方法说明](../../docs/METHODOLOGY.md)",
    ]
    if m["shap"]=="executed":
        lines.extend(["","图 A3 用于检查分类器主要依赖哪些输入。图中显示归因幅度，不能推断特征的因果作用。","",
                      figure("shap","分类器留出样本的平均绝对 SHAP 值","图 A3　柱长是留出样本的平均绝对归因。文本降维轴不对应单一可解释主题。","selection_shap")])
    report=REPORT/"FINAL_REPORT.md"
    report.write_text("\n".join(lines)+"\n",encoding="utf-8")
    for href in re.findall(r"\]\(([^)]+)\)",report.read_text(encoding="utf-8")):
        if "://" not in href:assert (report.parent/href).is_file(),href
    print(report,flush=True)


if __name__=="__main__":
    render()
