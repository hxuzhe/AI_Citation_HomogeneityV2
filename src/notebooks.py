"""Build and execute reader-facing notebooks against results of the full pipeline."""
from pathlib import Path
import json
import sys
import time

import nbformat as nb
from nbclient import NotebookClient

STAGES=[
 ("00_Data_and_Coverage","数据、字段和分析样本",["integrity","raw_audit","coverage","platforms_per_question"],["coverage"]),
 ("01_Concentration","平台引用是否依赖头部网站",["concentration","network_domains"],["concentration","network"]),
 ("02_Homogeneity_Nulls","同题引用超过随机基线多少",["homogeneity_nulls","null_sensitivity","pair_sensitivity"],["main_test","coverage_effect"]),
 ("03_Citation_Selection","候选引用预测和样本隔离",["selection_split","candidate_universe","selection_cv","selection_test","selection_conditional_test","ranking_larger_pools"],["candidate_selection"]),
 ("04_Model_Generalization","平台迁移、文本消融与模型解释",["platform_transfer","text_ablation","selection_permutation","supplement_overlap"],["transfer"]),
 ("05_Portfolio_and_Reporting","来源聚类、网络与最终验收",["cluster_grid","dbscan_grid","network_overview","validation"],["portfolio_pca"]),
]


def execute():
    root=Path.cwd()
    kernel=root/".runtime/jupyter/kernels/env1-rebuild"
    kernel.mkdir(parents=True,exist_ok=True)
    (kernel/"kernel.json").write_text(json.dumps(dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                                                          display_name="Python Env1",language="python")),encoding="utf-8")
    result=[]
    for stem,title,tables,figures in STAGES:
        doc=nb.v4.new_notebook()
        doc.metadata["kernelspec"]={"name":"env1-rebuild","display_name":"Python Env1","language":"python"}
        doc.cells.append(nb.v4.new_markdown_cell(f"# {title}\n\n本 Notebook 检查和呈现完整计算的结果。项目根目录运行 python -B run.py 可从原始数据重新生成。"))
        doc.cells.append(nb.v4.new_code_cell("import pandas as pd\nfrom pathlib import Path\nfrom IPython.display import display, Image\nassert Path('data/source_manifest.csv').exists()"))
        for name in tables:
            doc.cells.append(nb.v4.new_code_cell(f"results = pd.read_csv('outputs/tables/{name}.csv')\nprint(len(results), 'rows')\ndisplay(results.head(12))"))
        for name in figures:
            doc.cells.append(nb.v4.new_code_cell(f"display(Image(filename='outputs/figures/{name}.png', width=620))"))
        start=time.monotonic()
        NotebookClient(doc,kernel_name="env1-rebuild",timeout=180,resources={"metadata":{"path":str(root)}}).execute()
        assert all(c.execution_count is not None and all(o.output_type!="error" for o in c.outputs)
                   for c in doc.cells if c.cell_type=="code")
        dest=root/"notebooks"/f"{stem}.ipynb"
        nb.validate(doc);nb.write(doc,dest)
        result.append(dict(notebook=dest.name,status="executed",seconds=round(time.monotonic()-start,2)))
    (root/"outputs/logs/notebooks.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(len(result),"notebooks executed",flush=True)
