# 兼听则明：向多个AI提问真的提高信息覆盖度了吗？

**项目问题**　对同一道题追加一个 AI 助手，平均能新增多少可核查的来源？实际的同题重叠有多少超过主题、来源数量和网站频次可解释的随机基线？问题文本和平台组合能否预测这种重叠？

- [阅读研究报告](outputs/reports/FINAL_REPORT.md)
- [下载结果工作簿](outputs/tables/research_results.xlsx)
- [方法与限制](docs/METHODOLOGY.md)
- [数据限制](docs/LIMITATIONS.md)
- [行动计划逐项验收](docs/PLAN_COVERAGE.md)
- [固定版本与输入校验清单](data/source_manifest.csv)
- [执行过的 Notebook](notebooks)

## 复现

在 Python 3.12 环境中从根目录运行：

~~~powershell
python -m pip install -r requirements.txt
python -B restore_inputs.py --semantic-model
python -B run.py
~~~

完整运行使用 PyTorch CPU、Sentence Transformers、LightGBM、XGBoost 和 SHAP。环境中先安装与系统兼容的 PyTorch，便于使用句向量。本项目在 Windows Env1 验证。若无法安装 NLP 或解释依赖，训练仍比较 TF-IDF 和可用的模型，运行日志记录降级。结果 Notebook 在完整计算后生成并执行。

研究只使用 [AI Citation Patterns](https://github.com/danishashko/ai-citation-patterns)。本地项目保留输入原件。公开仓库提供固定提交与哈希清单，原件和预训练权重可从上游恢复。中间面板、拟合模型和运行日志通过完整执行生成。
