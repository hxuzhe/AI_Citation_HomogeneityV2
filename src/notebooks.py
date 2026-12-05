"""Build and execute reader-facing notebooks against results of the full pipeline."""
from pathlib import Path
import asyncio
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
 ("06_Incremental_Information_Coverage","增加平台能带来多少域名与 URL",["coverage_curve","coverage_combinations","coverage_direction","coverage_by_topic"],["distinct_coverage","directional_coverage"]),
 ("07_Concentration_Inference","平台、主题、题目和回答集中度",["concentration_platform_full","concentration_topic","concentration_answer_ci","concentration_paired_tests","concentration_rank_checks"],["concentration_intervals"]),
 ("08_Similarity_Metrics","替代重叠指标与主题比较",["similarity_metrics","similarity_topic_metrics","domain_platform_coverage"],["similarity_jaccard","similarity_cosine","similarity_weighted_jaccard"]),
 ("09_NLP_and_Unsupervised","文本维度、主题和引用组合聚类",["tfidf_svd_grid","topic_models_grid","topic_models_keywords","portfolio_algorithms","portfolio_topic_profile"],[]),
 ("10_Overlap_Regression","分组预测、参数搜索与误差",["overlap_regression_cv","overlap_regression_test","overlap_regression_search","overlap_split_robustness"],["overlap_regression"]),
 ("11_Classification_and_Interpretation","高同质化分类、迁移和模型可解释性",["overlap_classification","overlap_ablation","overlap_transfer","overlap_importance","overlap_pdp"],[]),
 ("12_Citation_Network","二部网络、中心性、投影及社区",["network_density","network_centrality","network_platform_projection","network_domain_core","network_community_comparison"],["network"]),
]

METHODS={
    "06":("src/coverage_study.py","同一批题逐题枚举子集。覆盖是域名并集大小，边际增量是相邻子集大小的平均差。"),
    "07":("src/source_structure.py","HHI 等于各来源份额的平方和。问题族自助区间与差值重排保留同一题内的相关性。"),
    "08":("src/source_structure.py","Jaccard 等于交集大小除以并集大小，频次向量提供余弦和加权 Jaccard。"),
    "09":("src/text_clusters.py","主题模型和来源组合聚类为描述实验，预测模型的主题和降维仅在训练内拟合。"),
    "10":("src/overlap_learning.py","RMSE 是预测误差平方均值的平方根。同一问题族在预测时只属于训练或测试。"),
    "11":("src/overlap_learning.py","分类阈值取训练分布上四分位数。置换重要性衡量打乱输入后的预测变化。"),
    "12":("src/source_structure.py","二部网络的边权记录一次回答对域名的引用事件数。投影边展示共享关系。"),
}


def execute():
    # Use the event loop supported by ZeroMQ on Env1 and release its kernel promptly.
    on_windows = sys.platform == "win32"
    if on_windows:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    root=Path.cwd()
    kernel=root/".runtime/jupyter/kernels/env1-rebuild"
    kernel.mkdir(parents=True,exist_ok=True)
    (kernel/"kernel.json").write_text(json.dumps(dict(argv=[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                                                          display_name="Python Env1",language="python")),encoding="utf-8")
    result=[]
    for stem,title,tables,figures in STAGES:
        doc=nb.v4.new_notebook()
        doc.metadata["kernelspec"]={"name":"env1-rebuild","display_name":"Python Env1","language":"python"}
        method,description=METHODS.get(stem[:2],("run.py","检查来源、样本与结果能否对账。"))
        doc.cells.append(nb.v4.new_markdown_cell(
            f"# {title}\n\n## 目标与方法\n\n{description}\n\n随机种子为 20261205。"
            f"代码入口见 [项目脚本](../{method})。项目根目录运行 `python -B run.py` 可从原始数据重新生成。"))
        doc.cells.append(nb.v4.new_code_cell("import pandas as pd\nfrom pathlib import Path\nfrom IPython.display import display, Image\nassert Path('data/source_manifest.csv').exists()"))
        for name in tables:
            doc.cells.append(nb.v4.new_code_cell(f"results = pd.read_csv('outputs/tables/{name}.csv')\nprint(len(results), 'rows')\ndisplay(results.head(12))"))
        for name in figures:
            doc.cells.append(nb.v4.new_code_cell(f"display(Image(filename='outputs/figures/{name}.png', width=620))"))
        doc.cells.append(nb.v4.new_markdown_cell(
            "## 交付与衔接\n\n本阶段已生成并检查下列结果表。后续的结论和图注见"
            " [研究报告](../outputs/reports/FINAL_REPORT.md)。\n\n"+
            "\n".join(f"- [{name}](../outputs/tables/{name}.csv)" for name in tables)))
        start=time.monotonic()
        NotebookClient(doc,kernel_name="env1-rebuild",timeout=180,
                       shutdown_kernel="immediate" if on_windows else "graceful",
                       resources={"metadata":{"path":str(root)}}).execute()
        assert all(c.execution_count is not None and all(o.output_type!="error" for o in c.outputs)
                   for c in doc.cells if c.cell_type=="code")
        dest=root/"notebooks"/f"{stem}.ipynb"
        nb.validate(doc);nb.write(doc,dest)
        result.append(dict(notebook=dest.name,status="executed",seconds=round(time.monotonic()-start,2)))
    (root/"outputs/logs/notebooks.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(len(result),"notebooks executed",flush=True)
