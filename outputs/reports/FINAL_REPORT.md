# 生成式 AI 搜索中的算法同质化与信息集中

基于 AI Citation Patterns 的可观测引用行为

## 1. 摘要

在 AI Citation Patterns 的标记引用样本中，chatgpt 的平台 HHI 最高（0.01600），gemini 最低（0.00263）。同题均值以 ai_mode 与 grok 最高（0.1547）。训练折选择的 ExtraTrees 在从未参加训练的问题族上取得测试 RMSE 0.1093、R² 0.150，均值基准的测试 RMSE 为 0.1186。这些结果反映本次抓取中由发布方标记的外部来源。

## 2. 研究问题

衡量平台内引用分配是否依赖头部来源、同题跨平台引用是否重合，评估问题文本能否预测重合，并考察共享域名如何连接各平台。

## 3. 数据来源

2026 年 5 月 12 日的 AI Citation Patterns 发布包。引用研究仅使用这套数据。保留五张 CSV 和发布方文档，文件来源、下载时间和 SHA256 见清单。[发布仓库](https://github.com/danishashko/ai-citation-patterns) · [来源清单](../../data/raw/source_manifest.csv)。

## 4. 数据结构

| 平台 | 响应 | 标记引用有效回答 | 未标记有效引用回答 | 抓取链接 |
| --- | --- | --- | --- | --- |
| ai_mode | 5000 | 4908 | 92 | 88392 |
| chatgpt | 1000 | 183 | 817 | 3529 |
| copilot | 990 | 868 | 122 | 8779 |
| gemini | 4780 | 1909 | 2871 | 13487 |
| grok | 970 | 850 | 120 | 30676 |
| perplexity | 970 | 0 | 970 | 8562 |

共 5,000 道实际问题、13,710 个响应与 153,425 条抓取链接。发布的回答表提供长度、句数和其他元数据，未包含完整回答正文。辅助 queries.csv 与实际问题逐字匹配仅一条不同问题，因此主题从实际问题中重新估计。国家字段对三个引擎整列缺失，只有一段采集窗口。[原表审计](../tables/audit_files.csv) · [覆盖模式](../tables/query_coverage_patterns.csv)。

## 5. 清洗规则

回答与引用以快照标签、平台、原问题和国家联结，快照标签本身在同一个抓取批次重复。标准化 URL 保留原地址、主机和注册域名。主分析保留标记为 True 的事件。Perplexity 发布的 8,562 行链接全为 False，其真正引用及空引用状态无法区分，故纳入六平台全抓取链接对照。比较保留成功采集但没有有效标记来源的回答，未采集的平台槽位不构造观测。[引用标记表](../tables/audit_citation_flags.csv) · [清洗对账](../tables/cleaning_summary.csv)。

## 6. 指标

集中度按平台计算回答—注册域名事件权重，同一回答内同一域名只计一次。源计次权重用作补充。双边均没有有效域名时 Jaccard 未定义，单边空集时为零。Cosine 和 Overlap 的分母要求两边都至少有一个来源，统计表提供相应口径。负样本限于同一道题其他观测平台引用的域名。[方法与定义](../../docs/METHODOLOGY.md)。

## 7. 来源集中度

| 平台 | 域名数 | HHI | 标准化熵 | Gini | Top 10 份额 |
| --- | --- | --- | --- | --- | --- |
| chatgpt | 677 | 0.01600 | 0.883 | 0.423 | 24.9% |
| ai_mode | 5462 | 0.01161 | 0.827 | 0.552 | 24.4% |
| copilot | 1638 | 0.00476 | 0.900 | 0.442 | 17.2% |
| grok | 2358 | 0.00394 | 0.895 | 0.475 | 16.1% |
| gemini | 4831 | 0.00263 | 0.925 | 0.365 | 11.3% |

HHI 可随可见来源数和头部权重变化。Gini 比较源频次的不平等程度，排序可以不同。单个回答的域名去重口径中，所有入样域名等权，HHI 为 $1/K$。原始频次 HHI 有额外信息。平台区间通过问题族自助重采样计算。在匹配问题上用问题族符号置换比较回答内 HHI。Kruskal–Wallis 和 Mann–Whitney 为补充描述，部分样本共享问题族。[平台区间](../tables/concentration_bootstrap.csv) · [配对检验](../tables/concentration_pair_tests.csv) · [Lorenz 图](../figures/concentration/lorenz.png)。

## 8. 同题引用趋同

| 平台组合 | 有效配对数 | 均值 | 95% 区间 | 双边均有标记引用的同题均值 | 随机错配基线 |
| --- | --- | --- | --- | --- | --- |
| ai_mode / grok | 964 | 0.1547 | 0.1441–0.1647 | 0.1769 | 0.0127 |
| ai_mode / copilot | 987 | 0.1148 | 0.1049–0.1257 | 0.1320 | 0.0097 |
| copilot / grok | 940 | 0.1130 | 0.1032–0.1228 | 0.1429 | 0.0092 |
| gemini / grok | 862 | 0.0585 | 0.0515–0.0662 | 0.1570 | 0.0080 |
| ai_mode / gemini | 4714 | 0.0574 | 0.0535–0.0611 | 0.1436 | 0.0079 |
| copilot / gemini | 898 | 0.0310 | 0.0259–0.0365 | 0.0893 | 0.0053 |
| chatgpt / grok | 851 | 0.0218 | 0.0174–0.0263 | 0.1048 | 0.0115 |
| ai_mode / chatgpt | 989 | 0.0170 | 0.0131–0.0212 | 0.0931 | 0.0228 |
| chatgpt / gemini | 425 | 0.0159 | 0.0111–0.0212 | 0.0645 | 0.0151 |
| chatgpt / copilot | 880 | 0.0159 | 0.0120–0.0205 | 0.0821 | 0.0065 |

23,560 个“题目—域名”对仅被一个入样平台引用，占 88.1%。双边均有来源的错配置换检验以同一个平台对支持集为基线，跨配对差异采用共同题目样本和问题族重采样。全五平台覆盖子样本的首位为 ai_mode/grok（0.1538）。描述性配对均值会受到实际引用覆盖率的影响。[配对区间与错配检验](../tables/pair_similarity_inference.csv) · [配对差异](../tables/pair_difference_tests.csv) · [同题分布](../figures/similarity/pair_distributions.png)。

## 9. NLP 与主题

使用 NLTK 分词、spaCy 实体、词与字符 TF-IDF，比较四个目标 SVD 维度。LDA、NMF 和 K-means 在六个主题个数下对比，按轮廓系数与 NPMI 排名选中 NMF（15 组）。主题是全样本文本的描述。监督学习的 NMF、词典和 SVD 在每个训练折拟合。句向量采用 sentence-transformers/all-MiniLM-L6-v2，运行状态为 executed。[词汇网格](../tables/tfidf_dimension_grid.csv) · [主题关键词](../tables/topic_keywords.csv) · [主题相似度](../tables/topic_pair_similarity.csv)。

## 10. 引用组合无监督学习

在有有效标记域名的“题目 × 平台”上应用二元、相对频次及 TF-IDF 输入。不同算法使用连续 SVD 空间或集合 Jaccard。主展示 TF-IDF K-means 使用 10 组、轮廓系数 0.245；轮廓评分在固定随机子样本评估。低维图描述原空间结构，不能用来定义正式距离。[聚类评价](../tables/clustering_evaluation.csv) · [组内高频域名](../tables/cluster_top_domains.csv)。

## 11. 监督学习

留出集含 2,593 个配对标签、1,051 道题和 972 个问题族。词典、主题变换、降维、标准化、参数调优均在训练内部。模型选择标准是训练 GroupKFold 的原始 RMSE。

| 模型 | 组内 CV RMSE | 测试 RMSE | 测试 R² | 截断后测试 RMSE |
| --- | --- | --- | --- | --- |
| ExtraTrees | 0.1191 | 0.1093 | 0.150 | 0.1093 |
| RandomForest | 0.1192 | 0.1093 | 0.149 | 0.1093 |
| LightGBM | 0.1193 | 0.1088 | 0.157 | 0.1088 |
| XGBoost | 0.1197 | 0.1097 | 0.143 | 0.1097 |
| CatBoost | 0.1199 | 0.1085 | 0.162 | 0.1084 |
| HistGradientBoosting | 0.1202 | 0.1100 | 0.138 | 0.1100 |
| ElasticNet | 0.1214 | 0.1102 | 0.135 | 0.1100 |
| Lasso | 0.1215 | 0.1102 | 0.135 | 0.1101 |
| GradientBoosting | 0.1218 | 0.1105 | 0.130 | 0.1105 |
| BayesianRidge | 0.1218 | 0.1108 | 0.125 | 0.1103 |
| Ridge | 0.1220 | 0.1112 | 0.119 | 0.1106 |
| OLS | 0.1223 | 0.1115 | 0.114 | 0.1108 |
| SVR | 0.1230 | 0.1124 | 0.100 | 0.1120 |
| DecisionTree | 0.1249 | 0.1153 | 0.053 | 0.1153 |
| KNN | 0.1293 | 0.1174 | 0.019 | 0.1174 |
| Dummy | 0.1299 | 0.1186 | -0.001 | 0.1186 |
| MLP | 0.1406 | 0.1296 | -0.197 | 0.1213 |

岭回归消融中，平台对单独的测试 RMSE 为 0.1130，加可用文本和语义特征后为 0.1114，变化 -0.0015。模型相对均值基准的测试 RMSE 降幅为 0.0093，问题族 Bootstrap 区间 [0.0065, 0.0123]。只看双方都有有效标记来源的 1,140 个留出配对时，所选模型的 RMSE 为 0.1552，R² 为 -0.093。高同质化分类阈值仅由训练集确定。独立测试中 LightGBM ROC-AUC 0.785、平均精确率 0.536，该项为测试集事后横向描述。迁移实验单独检查训练未见平台对，测试集继续保持问题族隔离。[消融](../tables/feature_ablation.csv) · [分类](../tables/classification_performance.csv) · [迁移](../tables/transfer_evaluation.csv) · [条件测试](../tables/regression_conditional_holdout.csv) · [基准区间](../tables/regression_benchmark_ci.csv) · [超参数](../tables/regression_parameter_search.csv) · [PyTorch 扩展](../tables/pytorch_extension.csv) · [模型复算](../tables/model_prediction_replay.csv)。

## 12. 模型解释

实际运行 TreeExplainer, LinearExplainer, KernelExplainer。独立测试集置换重要性中，assistant_pair 打乱后的平均 RMSE 增加最高（0.0173）。SHAP、PDP 和 ICE 描述特征对预测的贡献。当前题目的引文、回答长度和来源频次从未作为模型输入。就双方都有有效标记来源的子样本而言，负的 R² 表明总体留出改善不能直接视作对该子样本重叠程度的可靠预测。[SHAP 分组](../tables/shap_group_importance.csv) · [置换重要性](../tables/permutation_importance.csv)。

## 13. 引用网络

二部图含 5 个平台、11,366 个注册域名和 14,966 条边，1 个连通分量。全期共同出现的领先注册域名包括 reddit.com, youtube.com, nih.gov, wikipedia.org, mayoclinic.org。域名投影的边仅要求两个域名都曾被同一个平台引用，可用完整稀疏邻接输入复现。

| 算法 | 社区数 | 加权模块度 |
| --- | --- | --- |
| Louvain | 5 | 0.402 |
| Spectral | 5 | 0.336 |
| Greedy | 4 | 0.401 |
| Leiden | 5 | 0.402 |

[中心性](../tables/network_centrality.csv) · [社区](../tables/network_communities.csv) · [平台投影](../figures/network/assistant_projection.png)。

## 14. 稳健性

主样本最高均值组合为 ai_mode/grok。移除全样本前十来源后首位为 ai_mode/grok。另外报告 URL、主机、引文次数、全覆盖、仅双方有引用、长回答、题目重复与所有抓取链接。全抓取链接覆盖六平台，可能混入检索结果。回归评估替换三组随机种子、三种测试比例和三种验证折数。[同题稳健性](../tables/similarity_robustness.csv) · [集中度稳健性](../tables/concentration_robustness.csv) · [回归验证设计](../tables/regression_design_sensitivity.csv)。

## 15. 研究发现

本样本支持讨论平台内引用集中、同题来源重合、模型外推能力和网络结构。不同取样口径改变比较组和排名。报告中的模型效果限于相同抓取过程下留出的题目族，迁移表评估额外外推假设。

## 16. 研究局限

跨平台标记一致性无法从公开页面独立还原，采集只覆盖同一天，平台覆盖也不均衡。训练文本公开信息足以分析题目，但问题族分组基于模板规则，未必覆盖所有语义重述。没有回复全文和统一人工审核，不能判断引用真实性、证据支持或内部算法相同。[完整限制](../../docs/LIMITATIONS.md) · [验收表](../tables/quality_control.csv)。

## 17. 参考文献与软件

- Shashko, D. (2026). AI Citation Patterns. [数据与方法](https://github.com/danishashko/ai-citation-patterns)。
- Sentence Transformers. [all-MiniLM-L6-v2 模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)。
- Scikit-learn. [按组交叉验证方法](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)。
- Lundberg, S., Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. [论文](https://arxiv.org/abs/1705.07874)。
