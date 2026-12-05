# 数据字典

| 文件 | 观测粒度 | 用法 |
| --- | --- | --- |
| answers.csv | 捕获的问题–平台响应 | 以问题文本建题号，检查快照和平台 |
| citations.csv | 捕获回答的一条候选链接 | 标记引用、清理 URL、专门核对引用位置 |
| queries.csv | 发布方附带的题目字典 | 审计匹配率 |
| serp.csv | 自然搜索结果 | 包含在原文与字段审计 |
| source_pages.csv | 抓取的网页与页面特征 | 包含在原文与字段审计 |
| answers.parquet | 唯一已捕获回答 | answer_id、query_id、platform、family、topic |
| links.parquet | 捕获链接 | answer_id、来源 URL、注册域名与 marked |
| pair_overlap.parquet | 同一题的平台对 | 双边来源数、交集、并集、Jaccard |
| candidate_selection.parquet | 题目–平台–候选域名 | 其他平台 donor 列表、观察标签、样本划分 |
| selection_predictions.parquet | 留出候选 × 模型 | 真实标签和模型排序分数 |
| answer_panel.parquet | 已捕获回答 | 包括没有标记引用的回答、标记去重域名数及上游回答长度 |
| citation_events.parquet | 一条捕获链接事件 | 原始 URL、发布清洗 URL、再规范 URL、完整主机和注册域名 |
| citation_panel.parquet | 回答 × 规范 URL | 回答内 URL 去重 |
| query_assistant_domain_panel.parquet | 已捕获回答 × 同题候选域名 | 候选集合是纳入标记口径的同题并集，零表示观察中未引用 |
| query_pair_similarity.parquet | 同题 × 双边均有来源平台对 | Jaccard、频次余弦、加权 Jaccard、重叠系数 |
| coverage_by_question.parquet | 题目 × 覆盖口径 × 组合规模 | 并集、增量、零增量和重复比例，逐题等权计算 |
| concentration_panel.parquet | 口径 × 平台或回答或题目或主题 | 来源份额类指标及原始事件基数 |
| query_text_features.parquet | 题目 | 字符、词、平均词长、丰富度、问号、数字、句式与复杂度代理 |
| pair_model_split.parquet | 题目 × 平台对 | 固定分组、目标 Jaccard、训练或测试 |

原始文件摘要见 data/source_manifest.csv。URL 以协议、主机及去除跟踪参数和片段后的链接表示。域名对链接按 Public Suffix List 提取。topic 是描述性文本分组。family 为归并部分重复问题的启发式键。marked 表示发布方明确标记；False 的具体显示语义不可跨平台统一确认。
