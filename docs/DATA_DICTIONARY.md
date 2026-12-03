# 数据字典

| 文件 | 观测单位 | 核心真实字段 |
|---|---|---|
| answers.csv | 实际问题 × 平台采集响应 | snapshot_id、platform、query、country、timestamp、answer_word_count、answer_sentence_count、citation_count、links_count |
| citations.csv | 采集响应 × 链接事件 | 回答联结字段、citation_index、citation_url_raw、citation_url_clean、domain、cited_flag、fragment_raw、cited_sentence、cited_passage |
| queries.csv | 原仓库中的辅助题目 | query、category、intent、expected_answer_type。与实际响应中的不同问题仅逐字匹配一题 |
| serp.csv | 问题 × 自然搜索排名 | query、organic_rank、url、domain、title、snippet。只做审计，不进入预测 |
| source_pages.csv | 链接事件对应页面特征 | 回答联结字段、citation_index、页面文本片段、位置和页面结构。保留作审计，不进入预测 |

README.md、LICENSE 和两个原仓库方法脚本按原件保留。source_manifest.csv 记录下载来源、文件时间和哈希。字段逐列统计、前十行、键和表间匹配另见 outputs/tables 和 outputs/logs。

snapshot_id 是抓取批次标识，同一批次含多个题目。回答联结采用 snapshot_id、platform、query、country。后续生成内部 Answer ID 和精确题目 Query ID。国家缺失保留为缺失，未将美国写入其他三个平台。发布方 URL 和标记原样保留。citation_index 可观察，位置语义依赖抓取器。实际发布回答表缺少全文、模型版本和统一成功状态。响应表中观察到的零链接与无捕获响应不能互换。

关于观测覆盖、重复和有效链接，见 audit_keys.csv、audit_foreign_keys_all.csv、data_feasibility.csv、platform_descriptives.csv 和 audit_citation_flags.csv。
