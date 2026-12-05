# 行动计划验收

本轮沿用已确认的数据来源 AI Citation Patterns 和 Env1。按原行动计划核对证据文件。加入覆盖曲线，直接回答先问一个平台、再追加平台能多看到多少来源。以下路径均相对于项目根目录。

| 行动计划 | 核验内容 | 结果位置 |
| --- | --- | --- |
| 数据收集和留档 | 固定上游提交，检验 SHA256，逐文件审计、键和对账、原始记录与域名映射 | `data/source_manifest.csv`、`outputs/tables/raw_audit.csv`、`outputs/tables/raw_time_ranges.csv`、本地 `data/processed/audit_preview_*.parquet` |
| 清洗和分析粒度 | 保留无引用回答、同回答 URL 去重、域名去重、原始事件；提供四张面板及原始 URL、规范 URL 和主机映射 | 本地 `data/processed`、`outputs/tables/observed_candidate_support.csv` |
| 描述统计和集中度 | 平台、主题、题目和回答四层；原始与标准化 HHI、熵、有效来源、Gini 和四种 Top-K；家族自助区间、配对置换、秩检验及校正 | `concentration_platform_full.csv`、`concentration_topic.csv`、`concentration_paired_tests.csv`、本地 `concentration_panel.parquet` |
| 跨平台同质化 | 双随机基线、Jaccard、余弦、加权 Jaccard、重叠系数；同题配对样本和域名跨平台覆盖 | `homogeneity_nulls.csv`、`similarity_metrics.csv`、`similarity_topic_metrics.csv`、`domain_platform_coverage.csv` |
| 多平台来源覆盖 | 逐题枚举全部组合、固定共同题、逐步新增、零新增概率、主题差异和四种来源口径 | `coverage_curve.csv`、`coverage_combinations.csv`、`coverage_direction.csv`、`coverage_by_topic.csv` |
| 文本与特征 | 词级及字符级 TF-IDF、SVD 维度网格、LDA/NMF/K-means 主题、固定 MiniLM 句向量、基本文本特征 | `tfidf_svd_grid.csv`、`topic_models_grid.csv`、本地 `query_text_features.parquet`、`semantic_similarity.npy` |
| 无监督学习 | 二元、频次、TF-IDF 三种矩阵；K-means、Ward、Jaccard 平均与完全链接、DBSCAN、GMM、Spectral、HDBSCAN；PCA、SVD、t-SNE、UMAP | `portfolio_algorithms.csv`、`dbscan_grid.csv`、`portfolio_coordinates.csv`、`portfolio_topic_profile.csv` |
| 监督预测 | 引用预测与 Jaccard 回归；17 个候选回归模型，七族参数搜索；训练折选择、问题族留出、原始和截断预测、9 个候选高同质化分类模型 | `overlap_regression_cv.csv`、`overlap_regression_search.csv`、`overlap_regression_test.csv`、`overlap_classification.csv`、`selection_test.csv` |
| 扩展监督实验 | 单平台对向其他平台对迁移、未见平台、未见主题、文本特征组消融、训练比例/种子/折数敏感性 | `overlap_transfer.csv`、`overlap_ablation.csv`、`overlap_split_robustness.csv` |
| 模型解释 | 来源选择 SHAP 与分组置换；回归比较 Tree、Linear 和小样本 Kernel SHAP，并生成置换重要性、偏依赖和 ICE | `selection_shap.csv`、`overlap_shap.csv`、`overlap_importance.csv`、`overlap_pdp.csv`、本地 `overlap_ice.parquet` |
| 网络 | 二部中心性和密度、二元和频次边、平台与核心域名投影、社区算法比较 | `network_edge_weights.csv`、`network_centrality.csv`、`network_*projection.csv`、`network_domain_core.csv`、`network_community_comparison.csv` |
| 稳健性 | 同一共同样本与改指标、排除少量引文、异常长回答、重复文本、头部 1/5/10 站或全平台共有的头部站；解析失败记录审计 | `overlap_robustness_grid.csv`、`null_sensitivity.csv`、`integrity.csv` |
| 输出与复现 | 汇总报告、PNG/PDF、CSV/Excel、执行过的 Notebook、验收表、复算入口 | `outputs/reports/FINAL_REPORT.md`、`outputs/tables/research_results.xlsx`、`notebooks`、`validation.csv` |

## 数据和方法限制

- 上游回答表提供长度、列表等摘要字段，以及引用行中的局部片段。原始回答正文和统一标注的来源类别缺失。现有样本同日采集，时间留出和严格的历史流行度特征无法构造。
- Perplexity 的上游标记不可与其他五个平台等同解释。主样本使用五平台标记来源，六平台抓取链接用于对照。固定共同题保证各步可比，样本条件优先覆盖能同时取得五个平台标记来源的问题。
- 文本模块以英文短题口径处理，使用基础词法特征和固定预训练句向量。实体标签没有上游标准可校验，命名实体计数未进入模型。日期和数字使用确定性处理。
- 域名完整网络以边表和本地图数据保存。域名投影和绘图限制到核心节点，期刊式逐图复核优先于展示不易阅读的全网投影。
- 所有观察量衡量已采集的引用和链接。域名与文章计数不能单独判断观点差异、来源质量或论证独立性。平台型号、跨时间重复采样及其他地理与语言群体的稳定性留待相应数据验证。
