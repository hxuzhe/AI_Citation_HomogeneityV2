"""Execute all research notebooks from the project's Env1 interpreter."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from run_stage import ROOT
import nbformat as nb
from nbclient import NotebookClient

STAGES = [
    ("Project_Setup","项目初始化与版本核验","主要分析使用标记为引用的链接，原始抓取口径另作稳健性。",
     [],["cleaning_summary"],[]),
    ("Data_Download_and_Audit","公开数据来源与原表审计","逐文件哈希、字段、重复、复合主键和事件联结检查。",
     ["data_loader.audit"],["audit_files","audit_keys","audit_join_checks","audit_citation_flags"],[]),
    ("Data_Cleaning_and_Integration","回答、引用与来源清洗","以 snapshot_id、平台、原始问题、国家联结，按 Public Suffix List 解析注册域名。",
     ["data_cleaning.clean","supplement.audit"],["cleaning_summary","invalid_domain_rows"],[]),
    ("EDA_and_Descriptive_Statistics","平台与问题覆盖","无标记引用保留为观测回答，未采集平台组合不填零。",
     ["descriptive.analyze","visualization.descriptive"],["platform_descriptives","query_coverage"],["eda/query_coverage"]),
    ("Information_Concentration","信息来源集中度","$HHI=\\sum_d s_d^2$。回答内去重主口径及原始次数对照。区间使用问题族 Bootstrap。",
     ["concentration_metrics.analyze"],["platform_concentration","concentration_bootstrap","concentration_pair_tests"],["concentration/hhi","concentration/lorenz"]),
    ("Cross_Platform_Homogeneity","同题跨平台引用相似度","$J(A,B)=|A\\cap B|/|A\\cup B|$。仅一边空时 Jaccard 为 0，两边空时未定义。",
     ["similarity_metrics.analyze"],["pair_similarity_summary","pair_similarity_inference","query_domain_overlap"],["similarity/mean_jaccard","similarity/paired_intervals"]),
    ("NLP_and_Feature_Engineering","文本特征、主题建模与句向量","聚合描述使用全样本文本主题，机器学习在训练折单独拟合词典、主题和降维。",
     ["feature_engineering.analyze"],["topic_model_grid","topic_selection","tfidf_dimension_grid"],[]),
    ("Unsupervised_Learning","问题–平台引用组合聚类","分析有效域名组合。在二元集合上使用 Jaccard 距离，在连续降维特征上比较其他模型。",
     ["clustering.analyze","visualization.clustering"],["cluster_selection","clustering_evaluation","cluster_platforms"],["clustering/pca","clustering/tsne","clustering/umap"]),
    ("Supervised_Machine_Learning","监督预测、分类与迁移","按问题族划分样本。用训练组内 CV RMSE 选择回归模型，原始与截断分数都报告。",
     ["ml_models.analyze","ml_extensions.analyze","supplement.conditional_scores","supplement.benchmark_intervals","torch_extension.analyze","supplement.replay_predictions","visualization.ml"],["ml_split_summary","regression_performance","classification_performance","feature_ablation","regression_design_sensitivity"],["machine_learning/model_comparison","machine_learning/roc"]),
    ("Model_Interpretability_SHAP","预测归因与解释","SHAP 背景来自训练数据。置换重要性在留出集计算，PDP/ICE 表示模型预测行为。",
     ["explainability.analyze"],["shap_group_importance","shap_runtime","permutation_importance"],["shap/summary","shap/permutation_importance"]),
    ("Citation_Network_Analysis","平台–域名二部网络","边由标记引用产生。域名投影连接全期共同被某个平台引用的域名。",
     ["network_analysis.analyze","visualization.network"],["network_inventory","network_communities"],["network/assistant_projection","network/top30_bipartite"]),
    ("Robustness_and_Statistical_Tests","同题推断、主题统计与稳健性","报告不同口径的样本范围，置换基线在同一平台对的双边有来源回答中构造。",
     ["statistical_tests.analyze","visualization.concentration","visualization.similarity"],["similarity_robustness","concentration_robustness","pair_difference_tests","topic_pair_similarity"],["similarity/topics"]),
    ("Final_Results_and_Visualization","最终报告与验收","检查哈希、键、样本数、边界、训练/测试隔离和图表格式。",
     ["reporting.analyze"],["quality_control"],[]),
]


def build(index,record):
    filename,title,method,stages,tables,figures=record
    md=nb.v4.new_markdown_cell(f"# {index:02d} {title}\n\n## 研究目标与方法\n\n{method}\n\n"
        "统一数据来源为 AI Citation Patterns。项目根目录提供相对路径。可在 Env1 使用验证模式浏览已执行结果，或用完整重算模式复现计算。")
    calls=f"from src.notebook_support import step, table, chart, setup\nsetup()\nSTAGES={stages!r}\n"
    ## Phase 04–05 need inference artifacts only at the end of a complete staged run.
    code=nb.v4.new_code_cell(calls+"for name in STAGES:\n    step(name)")
    output=nb.v4.new_code_cell("\n".join([f"table({v!r})" for v in tables]+[f"chart({v!r})" for v in figures]))
    tail=nb.v4.new_markdown_cell("## 产出与下一阶段\n\n以上结果取自项目中保存的表格和图件。"
        "详细口径见 docs/METHODOLOGY.md，失败或欠缺的模块见实验日志。")
    return Path("notebooks")/f"{index:02d}_{filename}.ipynb",nb.v4.new_notebook(cells=[md,code,output,tail],metadata={
        "kernelspec":{"name":"ai-citation-v2-env1","display_name":"Python (AI Citation V2 Env1)","language":"python"},
        "language_info":{"name":"python"}})


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--review",action="store_true",help="Execute all cells with saved computation artifacts")
    parser.add_argument("--reuse-training",action="store_true",help="Reload saved models and verify every holdout prediction instead of refitting")
    parser.add_argument("--start",type=int,default=0);parser.add_argument("--end",type=int,default=12)
    args=parser.parse_args()
    os.environ["AI_CITATION_MODE"]="review" if args.review else ("replay" if args.reuse_training else "recompute")
    kernel=Path(".runtime/jupyter_data/kernels/ai-citation-v2-env1")
    kernel.mkdir(exist_ok=True,parents=True)
    (kernel/"kernel.json").write_text(json.dumps({"argv":[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
        "display_name":"Python (AI Citation V2 Env1)","language":"python"}),encoding="utf-8")
    for i,m in enumerate(STAGES):
        if not args.start<=i<=args.end: continue
        path,notebook=build(i,m)
        print(f"Executing {path.name}",flush=True)
        status="executed"
        try:
            NotebookClient(notebook,kernel_name="ai-citation-v2-env1",timeout=3600,
                           resources={"metadata":{"path":str(ROOT)}}).execute()
            for c in notebook.cells:
                if c.cell_type=="code":
                    assert c.execution_count is not None and not any(v.output_type=="error" for v in c.outputs)
        except Exception:
            status="failed";raise
        finally:
            nb.validate(notebook);nb.write(notebook,path)
            with Path("outputs/logs/notebook_execution.jsonl").open("a",encoding="utf-8") as f:
                f.write(json.dumps(dict(notebook=path.name,status=status,mode=os.environ["AI_CITATION_MODE"],python=sys.executable,
                                        utc=datetime.now(timezone.utc).isoformat()))+"\n")


if __name__=="__main__":
    main()
