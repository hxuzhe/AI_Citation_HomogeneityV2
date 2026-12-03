# 变量字典

| 变量 | 定义 |
|---|---|
| answer_id / query_id | 项目内部响应与精确问题 ID，保留原始联结字段 |
| query_family | 规范化文本后去掉常见任务模板和年份后缀得到的组 |
| flagged | 发布引用标记为 True |
| all_rows / flagged_rows | 一条响应的全部抓取链接行数 / 标记行数 |
| all_domains / flagged_domains | 对应口径中有效注册域名的去重数量 |
| source_host / source_domain | 原始来源主机、Public Suffix List 注册域名 |
| url | 规范化 URL，去定位片段和已识别追踪参数 |
| cited | 候选域名被该题该平台观测到引用为 1，否则为 0 |
| jaccard | 同题平台对注册域名交集数 / 并集数 |
| cosine / weighted_jaccard / overlap | 域名向量余弦、最小计数和除以最大计数和、交集除以较小集合大小 |
| hhi / normalized HHI | 份额平方和，归一化时扣除均匀基线 |
| shannon / effective_sources | 自然对数熵及其指数 |
| source_count / events | 统计分组内不同来源及加权事件数 |
| query_length / word_count | 原文本字符数、NLTK 词元数 |
| avg_word_length / vocabulary_richness | 词元平均字符数，词元种类数除以词元数 |
| named_entities / numeric_entities | spaCy 实体数、数字片段计数 |
| query_complexity | 词数加连接成分计数的两倍 |
| question_type | 基于明示规则划分的问题意图形式 |
| topic | 全样本描述性主题，训练折另行拟合预测主题 |
| sbert_* | 固定的外部预训练句向量，每折独立降维 |
| partition / cv_fold | 问题族随机划分、训练内部五折编号 |
