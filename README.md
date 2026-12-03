# 生成式 AI 搜索中的来源集中与引用趋同 V2

研究数据只使用 AI Citation Patterns（2026 年 5 月）。项目在 Env1 运行，保留 GitHub 原始文件、下载清单、逐题和逐引用面板、中间特征、模型、可执行 Notebook、CSV、Excel 与 PNG/PDF 图。

- [研究报告](outputs/reports/FINAL_REPORT.md)
- [Excel 结果工作簿](outputs/tables/research_results.xlsx)
- [数据字典](docs/DATA_DICTIONARY.md) · [变量字典](docs/VARIABLE_DICTIONARY.md) · [口径与复现](docs/METHODOLOGY.md)
- [实验记录](docs/EXPERIMENT_LOG.md) · [局限](docs/LIMITATIONS.md)

## 运行

在 Env1 激活后于项目根目录运行。

~~~powershell
python -B run_notebooks.py
~~~

该命令使用当前 Python 注册项目内内核并依序执行全部 Notebook。第五和第六本 Notebook 的推断区间和部分图由第十二本 Notebook 生成。只重看已保存结果并重新执行展示单元可运行：

~~~powershell
python -B run_notebooks.py --review
python -B verify_notebooks.py
~~~

如需按阶段执行，入口为 run_stage.py。此项目提供本地模型缓存及项目依赖，软件包和预训练权重保存在项目内。缺少外部软件时，先阅读 requirements.txt，辅助依赖说明见 requirements-optional.txt。原始数据清单以 SHA256 固定实际分析版本。

主口径仅使用原表明确标记的引用。Perplexity 的全部链接均未标记，保留在全抓取链接敏感性中。空引用与缺少平台回答分别处理。预测用按问题族的独立留出集与训练组内交叉验证。

已完成超参数搜索时，可用 python -B run_notebooks.py --reuse-training --start 8 --end 8 重新加载已拟合模型，逐模型复算留出预测并与原保存数值对账。

## GitHub 复现

公开仓库包含源码、Notebook、研究报告、CSV、Excel 和全部图表。数据来自 [AI Citation Patterns](https://github.com/danishashko/ai-citation-patterns)。源文件清单记录下载地址和 SHA256。原始数据、预训练权重、拟合模型、中间面板与运行日志由下面的命令下载或生成。

在 Env1 或兼容的 Python 3.12 环境中运行。安装可选 NLP 依赖前请先按操作系统安装所用的 PyTorch 版本。依赖的作用和原来的固定版本见 requirements 文件。

~~~powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-optional.txt
python -B restore_inputs.py --semantic-model
python -B run_notebooks.py
~~~

下载脚本会核对原始文件与既有清单的哈希。若上游更新了文件，请取得清单对应的原始版本后再复现。模型重放模式要求先完成完整训练。

## 完整研究报告

[详细报告（包含全部图表）](outputs/reports/DETAILED_REPORT.md)
