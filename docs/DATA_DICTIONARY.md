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

原始文件摘要见 data/source_manifest.csv。URL 以协议、主机及去除跟踪参数和片段后的链接表示。域名对链接按 Public Suffix List 提取。topic 是描述性文本分组。family 为归并部分重复问题的启发式键。marked 表示发布方明确标记；False 的具体显示语义不可跨平台统一确认。
