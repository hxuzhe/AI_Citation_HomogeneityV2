"""Reconcile the panel and prediction experiments and export portable result tables."""
from pathlib import Path
import ast
import re

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill, Font
from PIL import Image

from src.data import DERIVED,OUT,save


def workbook():
    order=["coverage","concentration","homogeneity_nulls","selection_test","platform_transfer","validation"]
    csvs=sorted(OUT.glob("*.csv"),key=lambda p:(order.index(p.stem) if p.stem in order else len(order),p.stem))
    sheets={}
    name=OUT/"research_results.xlsx"
    with pd.ExcelWriter(name,engine="openpyxl") as f:
        for i,p in enumerate(csvs,1):
            sheet=p.stem[:31]
            if sheet in sheets:sheet=f"{p.stem[:26]}_{i}"
            df=pd.read_csv(p)
            sheets[sheet]=len(df)
            df.to_excel(f,sheet_name=sheet,index=False)
            ws=f.sheets[sheet]
            ws.freeze_panes="A2"
            ws.auto_filter.ref=ws.dimensions
            ws.sheet_view.showGridLines=False
            for column in ws.iter_cols():
                header=column[0]
                header.fill=PatternFill("solid",fgColor="194452")
                header.font=Font(color="FFFFFF",bold=True)
                header.alignment=Alignment(vertical="center")
                ws.column_dimensions[header.column_letter].width=min(65,max(13,len(str(header.value))+4,
                     *[len(str(c.value))+2 for c in column[1:100] if c.value is not None]))
                for cell in column[1:]:
                    if cell.data_type=="f":cell.data_type="s"
                    if isinstance(cell.value,float):cell.number_format="0.0000"
    checked=load_workbook(name,read_only=True,data_only=True)
    for key,n in sheets.items():assert checked[key].max_row==n+1
    checked.close()
    return len(sheets)


def analyze():
    checks=[]
    def verify(label,ok):
        checks.append((label,bool(ok)))
        assert ok,label
    a=pd.read_parquet(DERIVED/"answers.parquet")
    c=pd.read_parquet(DERIVED/"links.parquet")
    q=pd.read_parquet(DERIVED/"queries.parquet")
    p=pd.read_parquet(DERIVED/"pair_overlap.parquet")
    cand=pd.read_parquet(DERIVED/"candidate_selection.parquet")
    pred=pd.read_parquet(DERIVED/"selection_predictions.parquet")
    train=cand.query("partition=='train'");test=cand.query("partition=='test'")
    keys=["query_id","platform","domain"]
    verify("Stable query and answer keys",q.query_id.is_unique and a.answer_id.is_unique and not a.duplicated(["query_id","platform"]).any())
    verify("Raw links reconcile at answer grain",c.groupby("answer_id").size().reindex(a.answer_id,fill_value=0).eq(a.set_index("answer_id").citation_count).all())
    verify("Pair units are unique",not p.duplicated(["query_id","platform_a","platform_b"]).any())
    verify("Intersection and union identity",p.union.eq(p.n_a+p.n_b-p.intersection).all() and np.allclose(p.jaccard,p.intersection/p.union,equal_nan=True))
    m=pd.read_csv(OUT/"homogeneity_nulls.csv")
    verify("Each null uses the observed both-citing cohort",len(m)==2*m.groupby(["platform_a","platform_b"]).ngroups and
           m.groupby(["platform_a","platform_b"])["observed"].nunique().eq(1).all())
    verify("Excess measure ties to observed minus random baseline",np.allclose(m.excess,m.observed-m.null_mean))
    verify("Candidate keys unique",not cand.duplicated(keys).any())
    verify("Target absent from candidate donors",all(p not in d.split() for p,d in cand[["platform","donors"]].itertuples(index=False,name=None)))
    actual=c.query("marked").dropna(subset=["registered_domain"])[["query_id","platform","registered_domain"]].drop_duplicates().rename(columns={"registered_domain":"domain"})
    merge=cand.merge(actual.assign(expected=1),on=keys,how="left",validate="one_to_one")
    verify("Candidate labels recomputed against raw marked links",merge.label.eq(merge.expected.fillna(0)).all())
    verify("No question or family between train and test",set(train.family).isdisjoint(test.family) and set(train.query_id).isdisjoint(test.query_id))
    verify("Held-out predictions use the same test candidates",pred.groupby("model").size().eq(len(test)).all() and
           pred.merge(test[keys],on=keys,how="left",indicator=True,validate="many_to_one")._merge.eq("both").all())
    rep=Path("outputs/reports/FINAL_REPORT.md")
    md=rep.read_text(encoding="utf-8")
    links=re.findall(r"\]\(([^)]+)\)",md)
    verify("Report links resolve",all("://" in url or (rep.parent/url).is_file() for url in links))
    figs=list(Path("outputs/figures").glob("*.png"))
    for fig in figs:
        with Image.open(fig) as opened:opened.verify()
    verify("Report includes figures and paired PDF",len(figs)>=8 and all(p.with_suffix(".pdf").is_file() and p.name in md for p in figs))
    for f in [Path("run.py"),*Path("src").glob("*.py")]:
        ast.parse(f.read_text(encoding="utf-8-sig"))
    verify("All Python source files parse",True)
    save("validation",pd.DataFrame(checks,columns=["check","passed"]))
    print(f"Validation: {len(checks)} passed; workbook: {workbook()} sheets",flush=True)


if __name__=="__main__":
    analyze()
