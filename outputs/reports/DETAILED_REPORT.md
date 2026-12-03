# 生成式 AI 搜索中的算法同质化与信息集中

**基于 AI Citation Patterns 的实证研究**  
采集窗口为 2026 年 5 月 12 日 20:43–21:06 UTC。分析单位包括回答、注册域名和同题平台对。

## 摘要

在发布方明确标记的引用样本中，ChatGPT 的来源集中度最高，HHI 为 **0.01600**；Gemini 最低，为 **0.00263**。同题域名重叠最高的是 Google AI Mode 与 Grok，平均 Jaccard 为 **0.1547**，95% 问题族 Bootstrap 区间为 **[0.1441, 0.1647]**。与此同时，**88.1%** 的题目–域名对只被一个入样平台引用。跨平台确有共同来源，但每道题通常仍有一部分来源只出现在单个平台。 [集中度结果](../tables/platform_concentration.csv) · [同题重叠结果](../tables/pair_similarity_inference.csv) · [题目–域名覆盖表](../tables/query_domain_overlap.csv)

17 种回归模型中，按训练集分组交叉验证选出的 Extra Trees，在独立留出集上的 RMSE 为 **0.1093**，均值基准为 **0.1186**。但在双方都有标记来源的 1,140 个留出配对上，测试 **$R^2=-0.093$**。实际应用可用模型给人工抽查排序。评估来源多样性时，仍需直接核对引文，尤其要区分回答有没有引用、不同平台用了哪些来源以及来源是否支持回答。 [模型评估](../tables/regression_performance.csv) · [条件留出评估](../tables/regression_conditional_holdout.csv)

## 一、收集数据与说明来源

### 1.1 样本怎样获得

唯一的研究数据是 Shashko 在 GitHub 发布的 **AI Citation Patterns，2026 年 5 月版**。本项目下载了该公开数据的原始文件。发布方负责收集平台回答，本项目从其公开快照重建可复查的逐题面板。五张原始 CSV、仓库说明和下载清单均保留，清单逐文件记录来源、时间、字节数和 SHA256。通用预训练句向量仅用于提取查询的文本特征。 [发布仓库](https://github.com/danishashko/ai-citation-patterns) · [原件清单](../../data/raw/source_manifest.csv)

**表 1　原始数据文件及使用方式**

| 文件 | 记录数 | 记录粒度 | 在本研究中的用途 |
| --- | ---: | --- | --- |
| answers.csv | 13,710 | 一道题在某平台的一次已捕获响应 | 确定问题、平台、采集时间、响应长度和零链接响应 |
| citations.csv | 153,425 | 一个回答的一条抓取链接 | 构造引用、注册域名、去重权重与同题重叠 |
| queries.csv | 520 | 仓库提供的辅助题目 | 只有 1 道不同题目能逐字匹配实际响应，因此未用其主题填补实际题目 |
| serp.csv | 44,348 | 题目 × 自然搜索结果排名 | 核对数据关联，未纳入模型特征 |
| source_pages.csv | 11,344 | 可关联到引用位置的网页特征行 | 核对链接与页面关联，未纳入模型特征 |

源文件共有 5,000 道实际问题。原始的快照标签会在同批多道题中重复，单用该字段会造成错误配对。实际采用“快照标签 × 平台 × 原始问题 × 国家字段”关联引用与回答，153,425 行链接全部匹配，逐回答链接数与发布方的计数一致。国家字段在 Copilot、Grok、Perplexity 整体缺失，保留缺失。回答表提供字数和句数，未公开完整回答文本。 [原表审计](../tables/audit_files.csv) · [连接键核验](../tables/audit_keys.csv) · [表间匹配](../tables/audit_foreign_keys_all.csv)

### 1.2 主样本如何定义

先保留原始链接、主机名和发布方标记，使用 Public Suffix List 识别注册域名。对 URL 去掉定位片段和已识别的追踪参数，保留其余查询参数。全部 153,425 条链接均可解析为 HTTP(S) 地址，其中 1 条无法识别有效注册域名。按回答–URL 去重后有 142,404 条事件。主集中度口径进一步规定，同一回答中同一注册域名最多计一次。 [清洗对账](../tables/cleaning_summary.csv) · [格式与覆盖审计](../tables/data_feasibility.csv)

主分析使用发布方标记为引用的链接。六个平台的标记口径可能不同，特别是 Perplexity 的 8,562 条抓取链接均为 False。研究保留其全链接结果用于六平台敏感性比较。主样本内，一个平台已捕获的回答若没有有效标记域名，保留该事实。题目没有某平台的响应记录时，该平台槽位视为未观测。 [引用标记核验](../tables/audit_citation_flags.csv)

![各平台已捕获回答数与覆盖差异](../figures/eda/answers.png)

**图 1　各平台已捕获回答数。** 计数单位为回答记录。同一平台内每个实际题目最多对应一条响应，不同平台的题目覆盖范围有差异。 [平台描述统计](../tables/platform_descriptives.csv)

## 二、描述数据与构造指标

### 2.1 覆盖与缺失

**表 2　平台响应和链接构成**

| 平台 | 捕获响应 | 抓取链接行 | 引用标记为 True 的行 | 至少一个有效标记域名的响应 | 占本平台响应 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Google AI Mode | 5,000 | 88,392 | 14,713 | 4,908 | 98.2% |
| ChatGPT | 1,000 | 3,529 | 1,805 | 183 | 18.3% |
| Copilot | 990 | 8,779 | 8,779 | 868 | 87.7% |
| Gemini | 4,780 | 13,487 | 13,463 | 1,909 | 39.9% |
| Grok | 970 | 30,676 | 5,485 | 850 | 87.6% |
| Perplexity | 970 | 8,562 | 0 | 0 | 0.0% |
| 合计 | 13,710 | 153,425 | 44,245 | 8,718 | 63.6% |

占比的分母是各平台已捕获响应数，合计按响应数加权。Perplexity 的 0.0% 表示公开文件中无有效标记域名。全部回答中，4,008 条没有抓取到任何链接，4,992 条没有有效标记域名。940 道题同时有六平台响应，3,780 道题只覆盖两个平台。主样本五平台共有 13,620 个已观测同题平台对，其中 1,110 个因双边标记域名均为空而没有可定义的 Jaccard，最终保留 12,510 个有效标签。 [平台统计](../tables/platform_descriptives.csv) · [覆盖模式](../tables/query_coverage.csv) · [平台对汇总](../tables/pair_similarity_summary.csv)

![题目按已覆盖的平台数量分布](../figures/eda/query_coverage.png)

**图 2　同一道题覆盖多少个平台。** 六个平台中，实际捕获平台数为 1、2、4、5、6，没有恰好覆盖三个平台的题目。 [平台覆盖表](../tables/query_coverage.csv)

### 2.2 从原始链接到研究变量

**表 3　核心变量与分母**

| 变量 | 计算单位 | 定义与解释 |
| --- | --- | --- |
| 注册域名 | 链接 | Public Suffix List 所识别的可注册域名。原始主机名用于稳健性检验 |
| 回答–域名事件 | 回答 × 注册域名 | 一个回答中同一有效域名出现一次或多次，主口径计为 1 |
| HHI | 平台、回答或分组 | 各来源的份额平方和，对高份额来源敏感 |
| Shannon 熵、有效来源数 | 平台或分组 | 熵为 $-\sum_d s_d\ln s_d$，其指数可理解为等份额来源的等效数量 |
| Gini、Top 10 份额 | 平台或分组 | 前者衡量已引用域名之间的引用量差异，后者度量排名前十的事件份额 |
| Jaccard | 题目 × 平台对 | 两平台注册域名的交集数除以并集数 |
| Cosine、Weighted Jaccard、Overlap | 题目 × 平台对 | 分别比较频次向量方向、交并权重和较小集合被覆盖程度 |
| 问题族 | 切分与推断 | 用文本规范化和模板规则归并近似题目，避免识别到的模板重复跨训练、测试集 |
| 文本预测特征 | 题目 | 题目长度、词数、实体数、问题类型、词与字符 TF-IDF、训练折主题分布及预训练句向量 |

设 $C_{a,d}$ 为平台 $a$ 引用域名 $d$ 的回答–域名事件数。令 $s_{a,d}=C_{a,d}/\sum_d C_{a,d}$，则

$$
HHI_a=\sum_d s_{a,d}^{\,2}.
$$

当来源有 $N$ 个且 $N>1$ 时，标准化 HHI 扣除均匀分布下的 $1/N$，再除以 $1-1/N$。在单条回答内，每个去重域名权重相同，因此有 $K$ 个有效来源时 $HHI=1/K$；附加的重复引文频次口径允许域名权重不同。 [方法文档](../../docs/METHODOLOGY.md) · [变量字典](../../docs/VARIABLE_DICTIONARY.md)

设 $D_{q,a}$ 和 $D_{q,b}$ 为两个平台对同一问题的有效标记域名集合。主标签为

$$
J_{q,a,b}=\frac{|D_{q,a}\cap D_{q,b}|}{|D_{q,a}\cup D_{q,b}|}.
$$

单边空、另一边非空时 $J=0$。双边都为空时分母为零，不进入主预测样本。Cosine 和 Overlap 需要双边非空。零值与未观测平台的含义不同，前者可参与配对的统计，后者缺少该配对的结果。 [相似度计算模块](../../src/similarity_metrics.py) · [数据字典](../../docs/DATA_DICTIONARY.md)

### 2.3 平台内来源集中

**表 4　平台内来源集中度，回答–注册域名去重口径**

| 平台 | 域名数 | HHI | 95% 问题族 Bootstrap 区间 | 标准化熵 | Gini | 前 10 份额 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| ChatGPT | 677 | 0.01600 | [0.01429, 0.01939] | 0.883 | 0.423 | 24.9% |
| Google AI Mode | 5,462 | 0.01161 | [0.01085, 0.01257] | 0.827 | 0.552 | 24.4% |
| Copilot | 1,638 | 0.00476 | [0.00431, 0.00589] | 0.900 | 0.442 | 17.2% |
| Grok | 2,358 | 0.00394 | [0.00373, 0.00460] | 0.895 | 0.475 | 16.1% |
| Gemini | 4,831 | 0.00263 | [0.00244, 0.00311] | 0.925 | 0.365 | 11.3% |

ChatGPT 的 HHI 和前十来源份额最高，Google AI Mode 的 Gini 最高。Gini 衡量已引用域名之间的频次差异，Google AI Mode 同时拥有更广的来源覆盖和更明显的长尾。按 HHI 排序与按 Gini 排序回答了两种不同的集中度问题。 [集中度表](../tables/platform_concentration.csv) · [Bootstrap 表](../tables/concentration_bootstrap.csv)

![五个平台的 HHI 和问题族 Bootstrap 区间](../figures/concentration/bootstrap.png)

**图 3　主口径平台 HHI 及 95% 区间。** 区间使用 1,499 次问题族重采样，可反映本采样设计下的变动。 [Bootstrap 结果](../tables/concentration_bootstrap.csv)

![头部注册域名引用份额随域名数的变化](../figures/concentration/top_k.png)

**图 4　各平台前 5、10、20、50 个注册域名的累计份额。** 分母是该平台全部标记引用的回答–域名事件。 [平台来源排名](../tables/platform_domain_ranking.csv) · [集中度表](../tables/platform_concentration.csv)

![五个平台引用份额的 Lorenz 曲线](../figures/concentration/lorenz.png)

**图 5　平台引用分布的 Lorenz 曲线。** 对角线代表各域名等份额，曲线离对角线越远，频次分配越不均。 [Lorenz 数据](../tables/lorenz_points.csv)

### 2.4 同题跨平台来源重叠

**表 5　同题配对 Jaccard，按主样本均值排序**

| 平台组合 | 有效配对 | 均值 | 95% 问题族区间 | 双边有标记来源时的均值 | 同支持集错配均值 |
| --- | ---: | ---: | --- | ---: | ---: |
| Google AI Mode / Grok | 964 | 0.1547 | [0.1441, 0.1647] | 0.1769 | 0.0127 |
| Google AI Mode / Copilot | 987 | 0.1148 | [0.1049, 0.1257] | 0.1320 | 0.0097 |
| Copilot / Grok | 940 | 0.1130 | [0.1032, 0.1228] | 0.1429 | 0.0092 |
| Gemini / Grok | 862 | 0.0585 | [0.0515, 0.0662] | 0.1570 | 0.0080 |
| Google AI Mode / Gemini | 4,714 | 0.0574 | [0.0535, 0.0611] | 0.1436 | 0.0079 |
| Copilot / Gemini | 898 | 0.0310 | [0.0259, 0.0365] | 0.0893 | 0.0053 |
| ChatGPT / Grok | 851 | 0.0218 | [0.0174, 0.0263] | 0.1048 | 0.0115 |
| Google AI Mode / ChatGPT | 989 | 0.0170 | [0.0131, 0.0212] | 0.0931 | 0.0228 |
| ChatGPT / Gemini | 425 | 0.0159 | [0.0111, 0.0212] | 0.0645 | 0.0151 |
| ChatGPT / Copilot | 880 | 0.0159 | [0.0120, 0.0205] | 0.0821 | 0.0065 |

例如，Google AI Mode 与 Gemini 的均值由 0.0574 上升到双边均有标记来源时的 0.1436。这个差距体现了引用覆盖对统计口径的影响。双边条件下还做了同支持集错配置换，也就是保留这组平台的回答，仅打乱其中一边的题目对应。10 个组合的同题重叠均高于各自的错配基线，Holm 校正后 $p=0.005$。这表明同题与跨题比较的来源重合程度不同。问题相关内容及共同来源供给均可能产生这种差异。 [区间与错配基线](../tables/pair_similarity_inference.csv) · [同一题目集合上的平台对差异](../tables/pair_difference_tests.csv)

![跨平台平均同题 Jaccard 热力图](../figures/similarity/mean_jaccard.png)

**图 6　平台对平均 Jaccard。** 对角线留空。各非对角格的有效样本量见表 5。 [矩阵与样本量](../tables/matrix_pair_n.csv)

![各平台对的平均 Jaccard 与置信区间](../figures/similarity/paired_intervals.png)

**图 7　平台对均值及 95% 问题族 Bootstrap 区间。** 平台对的原始覆盖不同。比较两组平台对时，应同时看共同题目样本。 [配对差异检验](../tables/pair_difference_tests.csv)

![一至五个平台共同引用的题目域名计数](../figures/similarity/shared_query_domains.png)

**图 8　题目–域名对被多少个平台引用。** 26,752 个观测到的题目–域名对中，23,560 个只出现于一个平台，只有 6 个在同一道题上被五个平台共同引用。 [覆盖分布](../tables/query_domain_overlap.csv)

## 三、选择机器学习方法并回答研究问题

### 3.1 为什么比较线性、树模型和神经网络

Jaccard 是 0 到 1 的有界结果，10 个组合里有 8 个的中位数为 0。均值模型给出无需识别平台或问题的基准，线性和岭回归用来检验文本及平台因素能否提供可解释的增量。随机森林、Extra Trees 和梯度提升树可捕捉不同平台组合与文本特征之间的非线性交互。KNN、SVR、MLP 与额外的 PyTorch 模型用于检验更复杂表示在独立题目上能否泛化。原始和截断到 $[0,1]$ 的分数均保留。 [配对分布](../tables/pair_similarity_summary.csv) · [调参与验证结果](../tables/regression_parameter_search.csv) · [PyTorch 实验](../tables/pytorch_extension.csv)

文本侧对 5,000 道实际问题做分词和命名实体识别，比较词、字符 TF-IDF 及 SVD 维度，运行 LDA、NMF 和 K-means 主题模型。描述性主题评价选出 15 组 NMF，最小一组 152 题，最大一组 730 题。监督模型在各训练折独立拟合词典、降维和主题变换。固定的 all-MiniLM-L6-v2 句向量只读取问题文本，其降维也在训练内部拟合。当前题目的回答长度及引用信息未用于预测。 [主题模型网格](../tables/topic_model_grid.csv) · [主题构成](../tables/topic_sizes.csv) · [句向量模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

**表 6　训练与独立测试划分**

| 样本 | 有效配对 | 精确问题 | 问题族 |
| --- | ---: | ---: | ---: |
| 训练 | 9,917 | 3,670 | 3,445 |
| 独立测试 | 2,593 | 1,051 | 972 |
| 合计 | 12,510 | 4,721 | 4,417 |

训练使用五折 GroupKFold。精确问题与可识别的问题族均未跨训练、测试集。模型与调参的排序取自训练折的 RMSE。测试集保留用于最终评价，平台覆盖与无引用发生率仍属于这次抓取设计的一部分。 [样本划分](../tables/ml_split_summary.csv) · [质量核验](../tables/quality_control.csv)

### 3.2 回归预测与业务可用性

**表 7　全部 17 种回归模型的分组验证与测试结果**

| 模型 | 训练 CV RMSE | 测试 MAE | 测试 MSE | 测试 RMSE | 测试 $R^2$ | 测试解释方差 | 截断后测试 RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ExtraTrees | 0.1191 | 0.0709 | 0.0119 | 0.1093 | 0.1498 | 0.1501 | 0.1093 |
| RandomForest | 0.1192 | 0.0720 | 0.0119 | 0.1093 | 0.1494 | 0.1498 | 0.1093 |
| LightGBM | 0.1193 | 0.0732 | 0.0118 | 0.1088 | 0.1571 | 0.1578 | 0.1088 |
| XGBoost | 0.1197 | 0.0743 | 0.0120 | 0.1097 | 0.1434 | 0.1441 | 0.1097 |
| CatBoost | 0.1199 | 0.0735 | 0.0118 | 0.1085 | 0.1621 | 0.1628 | 0.1084 |
| HistGradientBoosting | 0.1202 | 0.0740 | 0.0121 | 0.1100 | 0.1380 | 0.1400 | 0.1100 |
| ElasticNet | 0.1214 | 0.0757 | 0.0121 | 0.1102 | 0.1350 | 0.1352 | 0.1100 |
| Lasso | 0.1215 | 0.0760 | 0.0122 | 0.1102 | 0.1347 | 0.1350 | 0.1101 |
| GradientBoosting | 0.1218 | 0.0763 | 0.0122 | 0.1105 | 0.1304 | 0.1311 | 0.1105 |
| BayesianRidge | 0.1218 | 0.0761 | 0.0123 | 0.1108 | 0.1251 | 0.1251 | 0.1103 |
| Ridge | 0.1220 | 0.0763 | 0.0124 | 0.1112 | 0.1189 | 0.1189 | 0.1106 |
| OLS | 0.1223 | 0.0766 | 0.0124 | 0.1115 | 0.1140 | 0.1141 | 0.1108 |
| SVR | 0.1230 | 0.0737 | 0.0126 | 0.1124 | 0.0995 | 0.1049 | 0.1120 |
| DecisionTree | 0.1249 | 0.0766 | 0.0133 | 0.1153 | 0.0530 | 0.0539 | 0.1153 |
| KNN | 0.1293 | 0.0829 | 0.0138 | 0.1174 | 0.0193 | 0.0203 | 0.1174 |
| Dummy | 0.1299 | 0.0886 | 0.0141 | 0.1186 | -0.0013 | 0.0000 | 0.1186 |
| MLP | 0.1406 | 0.0913 | 0.0168 | 0.1296 | -0.1966 | -0.1918 | 0.1213 |

Extra Trees 按训练折 RMSE 排第一，独立测试 RMSE 为 0.1093。CatBoost 在本次独立测试的原始 RMSE 最低，为 0.1085，这一横向结果未用来更改训练折选出的主模型。Extra Trees 相对于均值基准的测试 RMSE 降幅为 0.0093，95% 问题族 Bootstrap 区间为 [0.0065, 0.0123]。 [回归性能](../tables/regression_performance.csv) · [基准差异区间](../tables/regression_benchmark_ci.csv)

![17 种回归模型按训练分组交叉验证与独立测试的 RMSE 对照](../figures/machine_learning/model_comparison.png)

**图 9　回归模型比较。** 蓝点表示训练分组交叉验证 RMSE，橙点表示同一独立测试集的 RMSE。 [回归性能表](../tables/regression_performance.csv)

**表 8　Extra Trees 在不同引用覆盖条件下的测试表现**

| 留出子样本 | 配对数 | 平均实际 Jaccard | Extra Trees RMSE | 全训练集均值基准 RMSE | Extra Trees $R^2$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部有效配对 | 2,593 | 0.0585 | 0.1093 | 0.1186 | 0.150 |
| 双方都有有效标记来源 | 1,140 | 0.1330 | 0.1552 | 0.1642 | −0.093 |
| 一方为空 | 1,453 | 0.0000 | 0.0491 | 0.0627 | 无可解释方差 |
| 双方各至少有两个域名 | 1,046 | 0.1307 | 0.1492 | 0.1583 | −0.090 |

“全训练集均值基准”使用同一个全样本训练均值来预测各子样本。$R^2$ 则按当前评估样本的结果均值构造平方和分母。双边有来源的子样本中，模型仍优于前一种基准，但在该子样本的 $R^2$ 为负。约 56% 的留出配对有一方为空，所有配对的总分会受到这些结构性零值影响。 [条件留出结果](../tables/regression_conditional_holdout.csv)

平台对单独进入岭回归时，测试 RMSE 为 **0.1130**，加入全部可用文本和语义特征后为 **0.1114**。留一平台迁移的五组 $R^2$ 均为负，90 个有方向的跨平台对迁移只有 3 个 $R^2$ 为正。留一主题迁移的 15 个主题中有 10 组 $R^2$ 为正。现有证据支持在相同采集设计下对新问题做有限排序。换平台时，应重新收集带标签的配对数据并独立校准。 [特征消融](../tables/feature_ablation.csv) · [迁移实验](../tables/transfer_evaluation.csv)

### 3.3 高重叠分类与模型解释

分类将训练标签第 75 百分位 **0.0909** 作为阈值，测试集 648 个正例，占 25.0%。Random Forest 的五折平均 ROC-AUC 略高于 LightGBM，两者四舍五入均为 0.779；LightGBM 在独立测试的 ROC-AUC 为 **0.785**、平均精确率为 **0.536**。在保存的分类阈值下，LightGBM 标记 827 个候选，找到 417 个真实高重叠配对，误报 410 个，漏掉 231 个。实际抽查应按人工预算、误报和漏报成本定阈值。 [分类交叉验证](../tables/classification_cv.csv) · [分类性能与混淆计数](../tables/classification_performance.csv)

![九种分类模型留出集的精确率召回率曲线](../figures/machine_learning/pr.png)

**图 10　高重叠分类的留出集精确率–召回率曲线。** 当人工复核资源有限时，应关注不同召回率下的精确率。 [分类结果](../tables/classification_performance.csv)

![LightGBM 高重叠预测的混淆矩阵](../figures/machine_learning/confusion.png)

**图 11　LightGBM 留出集混淆矩阵。** 坐标为真实类别与预测类别。高重叠标签来自训练集分位数。 [分类结果](../tables/classification_performance.csv)

置换平台对后，Extra Trees 留出 RMSE 平均增加 **0.0173**。置换整组题目文本特征后增加 **0.0087**，单独置换 SBERT 向量增加 **0.0030**。这些置换组存在重叠，结果不宜相加。Tree SHAP 对 240 个留出配对显示，平台对特征位居前列。Linear SHAP 和 Kernel SHAP 提供补充核验，后者使用 10 个留出配对。SHAP 图中的语义降维轴和主题维度仅表示模型表示中的特征。 [置换重要性](../tables/permutation_importance.csv) · [SHAP 分组](../tables/shap_group_importance.csv) · [运行记录](../tables/shap_runtime.csv)

![平台对与问题文本特征在留出集的置换重要性](../figures/shap/permutation_importance.png)

**图 12　Extra Trees 的留出集置换重要性。** 横轴为打乱指定特征组后的 RMSE 变化，误差线反映置换重复之间的标准差。 [置换重复明细](../tables/permutation_importance_repeats.csv)

![额外随机树模型在留出配对上的 SHAP 分布](../figures/shap/summary.png)

**图 13　Extra Trees 的 SHAP 贡献分布。** 一个点对应一个留出配对在一个特征上的贡献。颜色表示经预处理的特征取值。 [SHAP 特征表](../tables/shap_feature_importance.csv)

### 3.4 主题、无监督聚类与引用网络

题目主题下的平台相似度分布有差异。按单一主题问题族汇总的描述性秩检验覆盖 4,214 个问题族，但平台对的题目覆盖和标记比例仍可能随主题变化，不能把差异直接解释为主题的独立影响。另一方面，用 8,718 个有标记域名的“题目 × 平台”观测做来源组合聚类时，TF-IDF K-means 的 10 组结果在该算法网格内的轮廓系数最高，为 **0.245**。更换随机种子后，与主分组的一致性 ARI 为 **0.612–0.740**。聚类可用来选择人工抽查样本，不宜据此划定稳定的受众或来源类别。 [主题差异](../tables/topic_overlap_test.csv) · [引用聚类结果](../tables/clustering_evaluation.csv) · [聚类稳定性](../tables/clustering_stability.csv)

![主题和平台对的平均同题 Jaccard 热力图](../figures/similarity/topics.png)

**图 14　按问题主题与平台对计算的平均 Jaccard。** 跨格解读时结合主题数、平台配对覆盖与有效样本量。 [主题–平台对结果](../tables/topic_pair_similarity.csv)

![题目乘平台引用组合的 PCA 投影](../figures/clustering/pca.png)

**图 15　标记引用组合的二维投影。** 颜色为 TF-IDF K-means 组别。二维图用于查看分布。算法评价基于原分析空间。 [聚类坐标](../tables/cluster_coordinates.csv) · [组别来源特征](../tables/cluster_top_domains.csv)

二部网络包括 5 个平台、11,366 个注册域名以及 14,966 条边，形成 1 个连通分量。reddit.com、youtube.com 和 nih.gov 各连接五个平台，在回答–域名口径下分别有 1,384、1,101 和 620 个事件。Louvain 和 Leiden 各得到 5 个社区，加权模块度均约 0.402；快速贪心算法得到 4 个社区。网络边描述观察到的来源依赖，域名中心性或被引用次数都需要与内容质量分开评估。 [网络统计](../tables/network_inventory.csv) · [共同来源排名](../tables/shared_domains.csv) · [社区结果](../tables/network_communities.csv)

![五平台共同注册域名的投影网络](../figures/network/assistant_projection.png)

**图 16　平台投影网络。** 边上的数字是两个平台在整个采集期共同引用过的不同注册域名数。它与按同一道题计算的 Jaccard 属于不同统计量。 [平台投影数据](../tables/network_assistant_projection.csv)

![五个平台与引用次数最多的三十个域名构成的二部图](../figures/network/top30_bipartite.png)

**图 17　平台与头部域名的引用连接。** 完整网络用于估计中心性和社区。图中仅展示事件数排名前 30 的域名。 [网络边表](../tables/network_edges.csv)

## 四、主要发现与稳健性

**第一，引用来源的集中程度因平台与统计口径而异。** ChatGPT 的主样本 HHI 为 0.01600。全部五平台可配对题目子样本中，HHI 首位为 Google AI Mode（0.01773）；只剔除全样本第一大域名时，首位也变为 Google AI Mode。监测集中度应先明确共同题目、引文标记和去重口径，再解释平台排序。 [集中度稳健性](../tables/concentration_robustness.csv)

**第二，同题来源重叠高于错配基线，同时经常出现平台特有来源。** Google AI Mode–Grok 在主样本处于首位，按共同五平台题目、URL、原始主机或移除全样本前十大域名计算时仍居首。但引入六平台并改用全部抓取链接后，首位是 Google AI Mode–Perplexity。后一结果的测量对象包括未标记链接，适合说明数据定义对排序的影响。 [相似度稳健性](../tables/similarity_robustness.csv)

**表 9　关键敏感性比较，列示各口径平均 Jaccard 首位**

| 分析口径 | 均值首位的平台对 | 首位均值 |
| --- | --- | ---: |
| 五平台标记引用，注册域名 | Google AI Mode / Grok | 0.1547 |
| 五平台均有响应 | Google AI Mode / Grok | 0.1538 |
| 去重 URL | Google AI Mode / Grok | 0.0984 |
| 原始主机名 | Google AI Mode / Grok | 0.1472 |
| 去掉全样本前十个域名 | Google AI Mode / Grok | 0.1417 |
| 双方都有有效标记来源 | Google AI Mode / Grok | 0.1769 |
| 六平台全部抓取链接 | Google AI Mode / Perplexity | 0.2111 |

[完整情形、各配对样本量与排名](../tables/similarity_robustness.csv)

**第三，模型的实用价值主要在筛查排序。** 平台对提供了最强的预测信息，文本特征提供一定增量。总体留出结果优于均值基准，双方都有引文和迁移到未见平台时表现明显更弱。使用模型估计新平台或高风险话题的重叠，需要另行验证。 [条件留出结果](../tables/regression_conditional_holdout.csv) · [消融实验](../tables/feature_ablation.csv) · [跨平台与主题迁移](../tables/transfer_evaluation.csv)

**第四，共同核心来源和平台差异可以并存。** 实际引用图中存在跨平台连接的核心域名，许多域名则只连接少数平台。图上的集中度和重叠度用于描述发布样本中的引用行为。由于只有单日快照，没有统一的标记口径、完整回答文本或站点质量审核，研究无法识别内部搜索算法、训练数据或长期变化，也无法据此判定信息质量或市场竞争行为。 [中心性](../tables/network_centrality.csv) · [共同来源](../tables/shared_domains.csv) · [研究局限](../../docs/LIMITATIONS.md)

## 五、管理与政策应用

**表 10　将结果转化为可执行的审计与决策**

| 对象与决策 | 可以采取的行动 | 怎样评估行动 | 本研究的证据边界 |
| --- | --- | --- | --- |
| AI 搜索产品管理者，识别来源集中风险 | 在固定题库上持续记录有效引用覆盖、Top 10 份额、有效来源数及 HHI。对来源集中上升的题目抽查是否因少数高质量一手来源具备独有证据 | 在同一主题、语言、回答模式和题目集合上比较，同时人工检查引文是否支持回答、是否可访问及是否重复转载 | HHI 衡量分布。降低 HHI 的产品改动还需检验答案质量和来源可靠性 |
| 采购或知识管理团队，判断两个助手能否互补 | 在本机构问题集上做同题同周测评，分别记录单边无引文率、双边有引文时的 Jaccard，以及新增且经人工核对的来源数量 | 用“新增可用来源”衡量多工具带来的收益，同时记录复核时间和引用质量 | 本研究的全期网络或总体均值不足以证明某两个工具适合所有部门 |
| 审计与合规团队，分配人工复核资源 | 将分类分数用于排列复核顺序，优先检查高风险主题和高重叠候选。保留随机抽查以及低分样本，以便观测漏报 | 同时报告阈值、复核量、精确率、召回率和漏报。以本团队实际成本在独立样本上重新选阈值 | 当前 LightGBM 的 827 个阳性预测含 410 个误报。模型输出适合辅助分流 |
| 政策制定者或公共监督机构，提高平台可比较性 | 推动可审计的记录口径，包括匿名问题 ID、查询时间与地区、模型或产品版本、应答状态、候选链接和实际展示引用的区分 | 建立重复采集的同题面板，在固定支持集上披露覆盖率、集中度和配对重叠，并报告缺失和不确定性 | 本研究只覆盖单日且标记口径存在差异。持续监测和人工质量核对需要额外数据 |
| 公共信息发布方，识别信息可达性差异 | 在公共健康、教育等重要问题中核对本机构权威页面是否被引用、是否容易查证，并监测较少出现的平台 | 用同题测试比较可访问性、更新时效及引用正确性，按来源类别进行人工分层抽样 | 域名网络显示谁被引用。阅读量、信任度和政策传播效果需要独立证据 |

推荐把**引用覆盖、来源多样性、引文质量**设为并列观察项。单一指标上升可能来自引用增加、份额变化或标记方式改变。对来源集中和重叠的异常，先用同题共同样本复核，再依据用途决定是否需要调整产品、补充来源或扩大人工审核。 [覆盖核验](../tables/audit_citation_flags.csv) · [条件测试](../tables/regression_conditional_holdout.csv) · [错配与共同样本检验](../tables/pair_similarity_inference.csv)

### 复现与原始证据

在项目根目录使用 Env1 执行 python -B run_notebooks.py 可重算完整分析。监督模型已经由阶段脚本训练，已保存的 Notebook 08 复算了所有 26 个回归和分类模型的独立测试预测。复核结果记录在模型复算表。随附原报告保留了较短的实验版。 [复现说明](../../README.md) · [模型复算](../tables/model_prediction_replay.csv) · [Excel 结果](../tables/research_results.xlsx) · [原实验报告](FINAL_REPORT.md)

## 附录 A　全部补充图

正文保留与研究问题直接对应的核心图。以下补充覆盖诊断、统计替代口径、模型检查与网络结构。项目的原有 49 张图在正文和本附录中各嵌入一次，同时可在对应目录找到 PDF 版本。

### 覆盖与集中度

![各平台抓取链接总量](../figures/eda/captured_rows.png)

**图 A1　各平台抓取链接总量。** 记录单位为发布表中的一行抓取链接，包含标记与未标记链接。 [数据表](../tables/platform_descriptives.csv)

![各平台有有效标记域名的回答数](../figures/eda/marked_positive.png)

**图 A2　各平台有有效标记域名的回答数。** Perplexity 的零值仅表示公开标记口径。 [数据表](../tables/platform_descriptives.csv)

![五平台主口径 HHI](../figures/concentration/hhi.png)

**图 A3　五平台主口径 HHI。** 使用同一回答同一注册域名去重的计数权重。 [数据表](../tables/platform_concentration.csv)

![已引用域名频次的 Gini](../figures/concentration/gini.png)

**图 A4　已引用域名频次的 Gini。** 衡量各平台内部已出现来源之间的分配不均。 [数据表](../tables/platform_concentration.csv)

![标准化 Shannon 熵](../figures/concentration/normal_entropy.png)

**图 A5　标准化 Shannon 熵。** 用各平台观察到的来源数作归一化。 [数据表](../tables/platform_concentration.csv)

![有效来源数](../figures/concentration/effective_sources.png)

**图 A6　有效来源数。** Shannon 熵的指数，单位为等份额域名数。 [数据表](../tables/platform_concentration.csv)

![域名频次与排名](../figures/concentration/long_tail.png)

**图 A7　域名频次与排名。** 横纵轴均为对数刻度，每条线对应一个平台。 [数据表](../tables/platform_domain_ranking.csv)

![回答内 HHI 的分布](../figures/concentration/query_level_hhi.png)

**图 A8　回答内 HHI 的分布。** 使用标记引文的原始频次。重复域名保有频次权重。 [数据表](../tables/concentration_pair_tests.csv)

### 配对覆盖、替代相似度与共同来源

![每个平台组合的有效配对数](../figures/similarity/pair_n.png)

**图 A9　每个平台组合的有效配对数。** 只计 Jaccard 有定义的同题配对。 [数据表](../tables/matrix_pair_n.csv)

![平台组合的 Jaccard 中位数](../figures/similarity/median_jaccard.png)

**图 A10　平台组合的 Jaccard 中位数。** 用于判断平均值是否由部分高重叠题目拉动。 [数据表](../tables/matrix_median_jaccard.csv)

![平台组合的平均 Cosine](../figures/similarity/mean_cosine.png)

**图 A11　平台组合的平均 Cosine。** 用域名频次向量计算，需要双边均有来源。 [数据表](../tables/matrix_mean_cosine.csv)

![平台组合的平均加权 Jaccard](../figures/similarity/mean_weighted_jaccard.png)

**图 A12　平台组合的平均加权 Jaccard。** 用共同域名的较低频次和除以并集的较高频次和。 [数据表](../tables/matrix_mean_weighted_jaccard.csv)

![同题 Jaccard 的配对分布](../figures/similarity/pair_distributions.png)

**图 A13　同题 Jaccard 的配对分布。** 箱线图隐藏离群点以便阅读中位数和四分位区间。 [数据表](../tables/pair_similarity_summary.csv)

![跨五平台共同域名的引用量](../figures/similarity/shared_domains.png)

**图 A14　跨五平台共同域名的引用量。** 柱长为跨平台回答–域名事件数，聚合跨全部题目。 [数据表](../tables/shared_domains.csv)

### 主题与无监督聚类诊断

![K-means 组数与组内平方和](../figures/clustering/inertia.png)

**图 A15　K-means 组数与组内平方和。** 在 TF-IDF 降维空间中计算，平方和随组数增加通常下降。 [数据表](../tables/clustering_evaluation.csv)

![K-means 组数与轮廓系数](../figures/clustering/silhouette.png)

**图 A16　K-means 组数与轮廓系数。** 按固定随机子样本估计 TF-IDF K-means 的组内外分离程度。 [数据表](../tables/clustering_evaluation.csv)

![二元域名集合的平均链接树](../figures/clustering/dendrogram.png)

**图 A17　二元域名集合的平均链接树。** 相似度采用 Jaccard 距离，树展示截断的聚合分支。 [数据表](../tables/clustering_evaluation.csv)

![引用组合的 Truncated SVD 坐标](../figures/clustering/svd.png)

**图 A18　引用组合的 Truncated SVD 坐标。** 前两个坐标仅用于投影展示。 [数据表](../tables/cluster_coordinates.csv)

![引用组合的 t-SNE 投影](../figures/clustering/tsne.png)

**图 A19　引用组合的 t-SNE 投影。** 颜色由主 K-means 分组确定，图中远近不直接作为正式距离。 [数据表](../tables/cluster_coordinates.csv)

![引用组合的 UMAP 投影](../figures/clustering/umap.png)

**图 A20　引用组合的 UMAP 投影。** 在固定子样本上对引用组合进行二维展示。 [数据表](../tables/cluster_coordinates.csv)

![聚类内部的问题主题构成](../figures/clustering/topic_profile.png)

**图 A21　聚类内部的问题主题构成。** 先在聚类组内用样本数归一化，再比较主题占比。 [数据表](../tables/cluster_topics.csv)

### 分类性能与预测解释

![九种分类模型的独立测试 ROC 曲线](../figures/machine_learning/roc.png)

**图 A22　九种分类模型的独立测试 ROC 曲线。** 横轴为假正例率，纵轴为真正例率。 [数据表](../tables/classification_performance.csv)

![Extra Trees 特征平均绝对 SHAP 值](../figures/shap/bar.png)

**图 A23　Extra Trees 特征平均绝对 SHAP 值。** 绝对值汇总衡量对预测的贡献幅度。 [数据表](../tables/shap_feature_importance.csv)

![问题长度在 Extra Trees 中的 SHAP 依赖](../figures/shap/dependence.png)

**图 A24　问题长度在 Extra Trees 中的 SHAP 依赖。** 横轴为预处理后的特征值，纵轴为对预测的归因。 [数据表](../tables/shap_feature_importance.csv)

![单个留出配对的 SHAP 瀑布图](../figures/shap/waterfall.png)

**图 A25　单个留出配对的 SHAP 瀑布图。** 显示特征如何将模型基准预测推向该配对的输出。 [数据表](../tables/shap_runtime.csv)

![问题长度的部分依赖与个体预测曲线](../figures/shap/pdp_ice_query_length.png)

**图 A26　问题长度的部分依赖与个体预测曲线。** 蓝色粗线是测试个体预测曲线的平均，改变的是模型输入。 [数据表](../tables/pdp_ice_values.csv)

![问题复杂度的部分依赖与个体预测曲线](../figures/shap/pdp_ice_query_complexity.png)

**图 A27　问题复杂度的部分依赖与个体预测曲线。** 薄线表示部分留出个体的模型预测响应。 [数据表](../tables/pdp_ice_values.csv)

![命名实体数量的部分依赖与个体预测曲线](../figures/shap/pdp_ice_named_entities.png)

**图 A28　命名实体数量的部分依赖与个体预测曲线。** 在训练分布分位数网格上改变实体数，展示模型行为。 [数据表](../tables/pdp_ice_values.csv)

### 网络补充诊断

![完整平台–域名二部网络](../figures/network/full_bipartite.png)

**图 A29　完整平台–域名二部网络。** 完整域名与平台节点的连接示意，原始边可从表格下载。 [数据表](../tables/network_edges.csv)

![头部域名投影网络](../figures/network/domain_projection.png)

**图 A30　头部域名投影网络。** 两个域名若都被同一个平台引用，则生成投影边。 [数据表](../tables/network_domain_projection_core.csv)

![介数中心性靠前域名的引用事件数](../figures/network/centrality.png)

**图 A31　介数中心性靠前域名的引用事件数。** 先按介数排序，再查看其中的引用频次。柱长单位是回答–域名事件。 [数据表](../tables/network_centrality.csv)

![Louvain 社区及头部域名连接](../figures/network/communities.png)

**图 A32　Louvain 社区及头部域名连接。** 颜色表示完整网络的社区划分，图中只展示头部域名。 [数据表](../tables/network_communities.csv)

## 附录 B　完整分类结果与复现核验

**表 B1　全部 9 种分类模型的训练分组验证与测试结果**

| 模型 | 训练 CV ROC-AUC | 测试 ROC-AUC | 测试平均精确率 | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RandomForest | 0.779 | 0.783 | 0.519 | 0.754 | 0.508 | 0.532 | 0.520 |
| LightGBM | 0.779 | 0.785 | 0.536 | 0.753 | 0.504 | 0.644 | 0.565 |
| ExtraTrees | 0.777 | 0.779 | 0.521 | 0.751 | 0.501 | 0.596 | 0.544 |
| CatBoost | 0.771 | 0.778 | 0.522 | 0.741 | 0.486 | 0.623 | 0.546 |
| XGBoost | 0.770 | 0.783 | 0.530 | 0.779 | 0.590 | 0.384 | 0.465 |
| Logistic | 0.766 | 0.771 | 0.517 | 0.722 | 0.460 | 0.650 | 0.539 |
| SVM | 0.753 | 0.769 | 0.511 | 0.729 | 0.468 | 0.614 | 0.531 |
| DecisionTree | 0.728 | 0.701 | 0.427 | 0.742 | 0.485 | 0.511 | 0.498 |
| MLP | 0.728 | 0.742 | 0.471 | 0.751 | 0.502 | 0.412 | 0.453 |

按训练折平均 ROC-AUC 排序。精确率、召回率和 F1 使用项目保存的分类分数阈值。 [分类测试](../tables/classification_performance.csv) · [分类训练折](../tables/classification_cv.csv)

以下文件提供其他可复查的完整结果。 [模型选择及搜索](../tables/regression_parameter_search.csv) · [消融与迁移](../tables/feature_ablation.csv) · [不同随机划分](../tables/regression_design_sensitivity.csv) · [网络社区与成员](../tables/network_community_membership.csv) · [质量控制](../tables/quality_control.csv)

### 主要参考来源

- Shashko, D. (2026). *AI Citation Patterns*. 研究数据、来源及方法说明。 [公开仓库](https://github.com/danishashko/ai-citation-patterns)
- Sentence Transformers. *all-MiniLM-L6-v2*. 预训练文本特征提取器。 [模型卡](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- 项目留档。数据映射、样本口径、局限和执行记录。 [数据字典](../../docs/DATA_DICTIONARY.md) · [方法](../../docs/METHODOLOGY.md) · [局限](../../docs/LIMITATIONS.md) · [实验日志](../../docs/EXPERIMENT_LOG.md)
