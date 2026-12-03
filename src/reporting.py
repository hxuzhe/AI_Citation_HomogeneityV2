"""Produce traceable findings and verify important raw-to-output invariants."""
from pathlib import Path
import hashlib
import itertools
import json

import numpy as np
import pandas as pd

from src.common import DATA, FEATURES, FIGURES, INTERIM, LOGS, MODELS, OUT, RAW, TABLES, frame, read, save
from src.workbook import export


def verify():
    checks=[]
    def check(item,yes):
        checks.append((item,bool(yes)))
    raw=pd.read_csv("data/raw/source_manifest.csv")
    def hash_matches(r):
        if r.status!="saved":return False
        with (RAW/r.filename).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()==r.sha256
    check("All downloaded files retained and match the manifest",all(hash_matches(r) for r in raw.itertuples()))
    a=frame(DATA,"answer_panel")
    c=frame(INTERIM,"cleaned_citations")
    p=frame(DATA,"query_pair_similarity")
    b=frame(DATA,"query_assistant_domain_panel")
    m=frame(FEATURES,"ml_dataset")
    s=frame(FEATURES,"ml_split")
    check("Stable answer key and citation foreign key",a.answer_id.is_unique and c.citation_id.is_unique and c.answer_id.isin(a.answer_id).all())
    n=c.groupby("answer_id").size().reindex(a.answer_id,fill_value=0).to_numpy()
    check("Released counts reconcile at response grain",np.array_equal(n,a.citation_count) and n.sum()==len(c))
    check("Responses with no released links preserved",int((n==0).sum())==a.all_rows.eq(0).sum() and (n==0).any())
    check("Main pair rows observed and unique",not p.duplicated(["query_id","assistant_a","assistant_b"]).any() and p.assistant_a.lt(p.assistant_b).all())
    check("No bogus Perplexity empty citations in main pairs",not p.assistant_a.eq("perplexity").any() and not p.assistant_b.eq("perplexity").any())
    check("Pair union, intersection and undefined label treatment",p.union_count.eq(p.domains_a+p.domains_b-p.common_count).all()
            and np.allclose(p.jaccard,p.common_count/p.union_count,equal_nan=True)
            and p.jaccard.isna().eq(p.union_count.eq(0)).all())
    check("Alternative similarities bounded",all(p[v].dropna().between(-1e-12,1+1e-12).all() for v in ("cosine","weighted_jaccard","overlap")))
    pos=c.loc[c.flagged&c.valid_domain].drop_duplicates(["answer_id","source_domain"])
    check("Candidate positives tie to deduplicated marked citations",len(pos)==b.cited.sum() and not b.duplicated(["query_id","platform","domain"]).any())
    h=read("platform_concentration").query("scope=='marked' and unit=='source_domain' and grain=='answer_unique'").set_index("platform")
    h0=pos.groupby(["platform","source_domain"]).size().rename("n").reset_index()
    target=h0.groupby("platform").n.apply(lambda z:(np.square(z)/z.sum()**2).sum())
    check("Platform HHI independently recalculated",np.allclose(h.hhi,target.reindex(h.index)))
    check("ML dataset equals defined pair outcomes",len(m)==p.jaccard.notna().sum() and len(s)==len(m) and s.query_id.equals(m.query_id))
    train=s.query("partition=='train'"); test=s.query("partition=='test'")
    check("No exact or grouped query leakage",set(train.query_family).isdisjoint(test.query_family) and set(train.query_id).isdisjoint(test.query_id)
              and train.groupby("query_family").cv_fold.nunique().eq(1).all())
    r=read("regression_performance")
    pred=frame(FEATURES,"regression_test_predictions")
    check("All regressors scored on exactly one common holdout",len(pred)==len(r)*len(test)
             and pred.groupby("model").size().eq(len(test)).all() and pred.clipped.between(0,1).all())
    classes=read("classification_performance")
    cp=frame(FEATURES,"classification_test_predictions")
    check("All classifiers use the common held-out dataset",len(cp)==len(classes)*len(test)
          and cp.groupby("model").size().eq(len(test)).all() and cp.score.between(0,1).all())
    ix=test[["query_id","pair"]].drop_duplicates()
    check("Every held-out prediction joins to the same test keys",pred.merge(ix,on=["query_id","pair"],how="left",indicator=True,validate="many_to_one")._merge.eq("both").all())
    inv=read("network_inventory").iloc[0]
    check("Network edges and incidence reconcile",read("network_edges").answer_incidence.sum()==len(pos)
              and read("network_edges").shape[0]==inv.edges)
    png={p.relative_to(FIGURES).with_suffix("") for p in FIGURES.rglob("*.png")}
    pdf={p.relative_to(FIGURES).with_suffix("") for p in FIGURES.rglob("*.pdf")}
    check("Every figure exported in both formats and multiple modules covered",png==pdf and len(png)>=30)
    result=save("quality_control",pd.DataFrame(checks,columns=["check","passed"]))
    if not result.passed.all():raise AssertionError(result.loc[~result.passed].to_string(index=False))
    return result


def table(headers,rows):
    line=lambda cells: "| "+" | ".join(map(str,cells))+" |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*(line(row) for row in rows)])


def report():
    a=read("platform_descriptives")
    audit=read("cleaning_summary").iloc[0]
    conc=read("platform_concentration").query("scope=='marked' and unit=='source_domain' and grain=='answer_unique'").sort_values("hhi",ascending=False)
    sim=read("pair_similarity_inference").sort_values("estimate",ascending=False)
    reg=read("regression_performance").sort_values("cv_rmse")
    clf=read("classification_performance").sort_values("roc_auc",ascending=False)
    cl=read("cluster_selection").iloc[0]
    ab=read("feature_ablation").set_index("specification")
    wr=read("similarity_robustness")
    head=wr.loc[wr["rank"].eq(1)]
    base=head.query("scenario=='main_registered'").iloc[0]
    balanced=head.query("scenario=='all_five_matched'").iloc[0]
    drop10=head.query("scenario=='drop_top_10'").iloc[0]
    groups=read("network_communities").drop_duplicates("method")
    network=read("network_inventory").iloc[0]
    core=read("shared_domains")
    both=core.sort_values(["platforms","answer_domain_count"],ascending=False)
    cov=read("query_domain_overlap")
    suff=int(cov.iloc[0].query_domain_count)
    cut=clf.iloc[0]
    topic=read("topic_selection").iloc[0]
    meta=json.loads((LOGS/"sentence_embedding.json").read_text(encoding="utf-8"))
    scores=read("shap_runtime")
    top_perm=read("permutation_importance").iloc[0]
    split=read("ml_split_summary").set_index("partition")
    top=conc.iloc[0]; low=conc.iloc[-1]; strongest=sim.iloc[0]; best=reg.iloc[0]
    dummy=reg.loc[reg.model.eq("Dummy")].iloc[0]
    gain=read("regression_benchmark_ci").set_index("model").loc[best.model]
    base_pair_gap=ab.loc["all_available","rmse"]-ab.loc["pair_only","rmse"]
    both_citing=read("regression_conditional_holdout").query("subset=='both_platforms_marked_sources'").set_index("model").loc[best.model]
    s1=table(["平台","响应","标记引用有效回答","未标记有效引用回答","抓取链接"],
             [(r.platform,int(r.answers),int(r.marked_positive),int(r.marked_zero),int(r.captured_rows)) for r in a.itertuples()])
    s2=table(["平台","域名数","HHI","标准化熵","Gini","Top 10 份额"],
             [(r.platform,int(r.source_count),f"{r.hhi:.5f}",f"{r.normal_entropy:.3f}",f"{r.gini:.3f}",f"{r.top10:.1%}") for r in conc.itertuples()])
    s3=table(["平台组合","有效配对数","均值","95% 区间","双边均有标记引用的同题均值","随机错配基线"],
             [(r.assistant_a+" / "+r.assistant_b,int(r.valid_pairs),f"{r.estimate:.4f}",
               f"{r.ci_low:.4f}–{r.ci_high:.4f}",f"{r.matched_both_citing_jaccard:.4f}",f"{r.mismatched_mean:.4f}") for r in sim.itertuples()])
    s4=table(["模型","组内 CV RMSE","测试 RMSE","测试 R²","截断后测试 RMSE"],
             [(r.model,f"{r.cv_rmse:.4f}",f"{r.raw_rmse:.4f}",f"{r.raw_r2:.3f}",f"{r.clipped_rmse:.4f}") for r in reg.itertuples()])
    s5=table(["算法","社区数","加权模块度"],[(r.method,r.communities,f"{r.modularity:.3f}") for r in groups.itertuples()])
    positive=scores.query("status=='executed'").method.unique()
    markdown=f"""# 生成式 AI 搜索中的算法同质化与信息集中

基于 AI Citation Patterns 的可观测引用行为

## 1. 摘要

在 AI Citation Patterns 的标记引用样本中，{top.platform} 的平台 HHI 最高（{top.hhi:.5f}），{low.platform} 最低（{low.hhi:.5f}）。同题均值以 {strongest.assistant_a} 与 {strongest.assistant_b} 最高（{strongest.estimate:.4f}）。训练折选择的 {best.model} 在从未参加训练的问题族上取得测试 RMSE {best.raw_rmse:.4f}、R² {best.raw_r2:.3f}，均值基准的测试 RMSE 为 {dummy.raw_rmse:.4f}。这些结果反映本次抓取中由发布方标记的外部来源。

## 2. 研究问题

衡量平台内引用分配是否依赖头部来源、同题跨平台引用是否重合，评估问题文本能否预测重合，并考察共享域名如何连接各平台。

## 3. 数据来源

2026 年 5 月 12 日的 AI Citation Patterns 发布包。引用研究仅使用这套数据。保留五张 CSV 和发布方文档，文件来源、下载时间和 SHA256 见清单。[发布仓库](https://github.com/danishashko/ai-citation-patterns) · [来源清单](../../data/raw/source_manifest.csv)。

## 4. 数据结构

{s1}

共 {audit.queries:,} 道实际问题、{audit.answers:,} 个响应与 {audit.source_rows:,} 条抓取链接。发布的回答表提供长度、句数和其他元数据，未包含完整回答正文。辅助 queries.csv 与实际问题逐字匹配仅一条不同问题，因此主题从实际问题中重新估计。国家字段对三个引擎整列缺失，只有一段采集窗口。[原表审计](../tables/audit_files.csv) · [覆盖模式](../tables/query_coverage_patterns.csv)。

## 5. 清洗规则

回答与引用以快照标签、平台、原问题和国家联结，快照标签本身在同一个抓取批次重复。标准化 URL 保留原地址、主机和注册域名。主分析保留标记为 True 的事件。Perplexity 发布的 8,562 行链接全为 False，其真正引用及空引用状态无法区分，故纳入六平台全抓取链接对照。比较保留成功采集但没有有效标记来源的回答，未采集的平台槽位不构造观测。[引用标记表](../tables/audit_citation_flags.csv) · [清洗对账](../tables/cleaning_summary.csv)。

## 6. 指标

集中度按平台计算回答—注册域名事件权重，同一回答内同一域名只计一次。源计次权重用作补充。双边均没有有效域名时 Jaccard 未定义，单边空集时为零。Cosine 和 Overlap 的分母要求两边都至少有一个来源，统计表提供相应口径。负样本限于同一道题其他观测平台引用的域名。[方法与定义](../../docs/METHODOLOGY.md)。

## 7. 来源集中度

{s2}

HHI 可随可见来源数和头部权重变化。Gini 比较源频次的不平等程度，排序可以不同。单个回答的域名去重口径中，所有入样域名等权，HHI 为 $1/K$。原始频次 HHI 有额外信息。平台区间通过问题族自助重采样计算。在匹配问题上用问题族符号置换比较回答内 HHI。Kruskal–Wallis 和 Mann–Whitney 为补充描述，部分样本共享问题族。[平台区间](../tables/concentration_bootstrap.csv) · [配对检验](../tables/concentration_pair_tests.csv) · [Lorenz 图](../figures/concentration/lorenz.png)。

## 8. 同题引用趋同

{s3}

{int(suff):,} 个“题目—域名”对仅被一个入样平台引用，占 {suff/cov.query_domain_count.sum():.1%}。双边均有来源的错配置换检验以同一个平台对支持集为基线，跨配对差异采用共同题目样本和问题族重采样。全五平台覆盖子样本的首位为 {balanced.assistant_a}/{balanced.assistant_b}（{balanced.mean_jaccard:.4f}）。描述性配对均值会受到实际引用覆盖率的影响。[配对区间与错配检验](../tables/pair_similarity_inference.csv) · [配对差异](../tables/pair_difference_tests.csv) · [同题分布](../figures/similarity/pair_distributions.png)。

## 9. NLP 与主题

使用 NLTK 分词、spaCy 实体、词与字符 TF-IDF，比较四个目标 SVD 维度。LDA、NMF 和 K-means 在六个主题个数下对比，按轮廓系数与 NPMI 排名选中 {topic.method}（{int(topic.k)} 组）。主题是全样本文本的描述。监督学习的 NMF、词典和 SVD 在每个训练折拟合。句向量采用 {meta["model"]}，运行状态为 {meta["status"]}。[词汇网格](../tables/tfidf_dimension_grid.csv) · [主题关键词](../tables/topic_keywords.csv) · [主题相似度](../tables/topic_pair_similarity.csv)。

## 10. 引用组合无监督学习

在有有效标记域名的“题目 × 平台”上应用二元、相对频次及 TF-IDF 输入。不同算法使用连续 SVD 空间或集合 Jaccard。主展示 TF-IDF K-means 使用 {int(cl.clusters)} 组、轮廓系数 {cl.silhouette:.3f}；轮廓评分在固定随机子样本评估。低维图描述原空间结构，不能用来定义正式距离。[聚类评价](../tables/clustering_evaluation.csv) · [组内高频域名](../tables/cluster_top_domains.csv)。

## 11. 监督学习

留出集含 {int(split.loc["test","rows"]):,} 个配对标签、{int(split.loc["test","queries"]):,} 道题和 {int(split.loc["test","families"]):,} 个问题族。词典、主题变换、降维、标准化、参数调优均在训练内部。模型选择标准是训练 GroupKFold 的原始 RMSE。

{s4}

岭回归消融中，平台对单独的测试 RMSE 为 {ab.loc["pair_only","rmse"]:.4f}，加可用文本和语义特征后为 {ab.loc["all_available","rmse"]:.4f}，变化 {base_pair_gap:+.4f}。模型相对均值基准的测试 RMSE 降幅为 {gain.test_rmse_gain_vs_mean:.4f}，问题族 Bootstrap 区间 [{gain.ci_low:.4f}, {gain.ci_high:.4f}]。只看双方都有有效标记来源的 {int(both_citing.rows):,} 个留出配对时，所选模型的 RMSE 为 {both_citing.rmse:.4f}，R² 为 {both_citing.r2:.3f}。高同质化分类阈值仅由训练集确定。独立测试中 {cut.model} ROC-AUC {cut.roc_auc:.3f}、平均精确率 {cut.pr_auc:.3f}，该项为测试集事后横向描述。迁移实验单独检查训练未见平台对，测试集继续保持问题族隔离。[消融](../tables/feature_ablation.csv) · [分类](../tables/classification_performance.csv) · [迁移](../tables/transfer_evaluation.csv) · [条件测试](../tables/regression_conditional_holdout.csv) · [基准区间](../tables/regression_benchmark_ci.csv) · [超参数](../tables/regression_parameter_search.csv) · [PyTorch 扩展](../tables/pytorch_extension.csv) · [模型复算](../tables/model_prediction_replay.csv)。

## 12. 模型解释

实际运行 {", ".join(positive)}。独立测试集置换重要性中，{top_perm.group} 打乱后的平均 RMSE 增加最高（{top_perm["mean"]:.4f}）。SHAP、PDP 和 ICE 描述特征对预测的贡献。当前题目的引文、回答长度和来源频次从未作为模型输入。就双方都有有效标记来源的子样本而言，负的 R² 表明总体留出改善不能直接视作对该子样本重叠程度的可靠预测。[SHAP 分组](../tables/shap_group_importance.csv) · [置换重要性](../tables/permutation_importance.csv)。

## 13. 引用网络

二部图含 {int(network.assistants)} 个平台、{int(network.domains):,} 个注册域名和 {int(network.edges):,} 条边，{int(network.components)} 个连通分量。全期共同出现的领先注册域名包括 {", ".join(both.domain.head(5))}。域名投影的边仅要求两个域名都曾被同一个平台引用，可用完整稀疏邻接输入复现。

{s5}

[中心性](../tables/network_centrality.csv) · [社区](../tables/network_communities.csv) · [平台投影](../figures/network/assistant_projection.png)。

## 14. 稳健性

主样本最高均值组合为 {base.assistant_a}/{base.assistant_b}。移除全样本前十来源后首位为 {drop10.assistant_a}/{drop10.assistant_b}。另外报告 URL、主机、引文次数、全覆盖、仅双方有引用、长回答、题目重复与所有抓取链接。全抓取链接覆盖六平台，可能混入检索结果。回归评估替换三组随机种子、三种测试比例和三种验证折数。[同题稳健性](../tables/similarity_robustness.csv) · [集中度稳健性](../tables/concentration_robustness.csv) · [回归验证设计](../tables/regression_design_sensitivity.csv)。

## 15. 研究发现

本样本支持讨论平台内引用集中、同题来源重合、模型外推能力和网络结构。不同取样口径改变比较组和排名。报告中的模型效果限于相同抓取过程下留出的题目族，迁移表评估额外外推假设。

## 16. 研究局限

跨平台标记一致性无法从公开页面独立还原，采集只覆盖同一天，平台覆盖也不均衡。训练文本公开信息足以分析题目，但问题族分组基于模板规则，未必覆盖所有语义重述。没有回复全文和统一人工审核，不能判断引用真实性、证据支持或内部算法相同。[完整限制](../../docs/LIMITATIONS.md) · [验收表](../tables/quality_control.csv)。

## 17. 参考文献与软件

- Shashko, D. (2026). AI Citation Patterns. [数据与方法](https://github.com/danishashko/ai-citation-patterns)。
- Sentence Transformers. [all-MiniLM-L6-v2 模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)。
- Scikit-learn. [按组交叉验证方法](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)。
- Lundberg, S., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. [论文](https://arxiv.org/abs/1705.07874)。
"""
    target=OUT/"FINAL_REPORT.md";target.write_text(markdown,encoding="utf-8")
    return target


def analyze():
    verify()
    output=report()
    workbook=export()
    return str(output),workbook.to_dict(orient="records")
