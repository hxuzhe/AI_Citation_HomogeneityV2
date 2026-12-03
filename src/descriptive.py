"""Observed response support and indivisible comparative sample counts."""
import pandas as pd
from src.common import DATA, INTERIM, frame, save


def analyze():
    a=frame(DATA,"answer_panel")
    d=frame(INTERIM,"cleaned_citations")
    g=a.groupby("platform").agg(answers=("answer_id","size"), queries=("query_id","nunique"), families=("query_family","nunique"),
        captured_rows=("all_rows","sum"), marked_rows=("flagged_rows","sum"),
        captured_positive=("all_domains",lambda x:x.gt(0).sum()), marked_positive=("flagged_domains",lambda x:x.gt(0).sum()),
        response_words_median=("answer_word_count","median"), country_observed=("country","count"),
        capture_min=("timestamp","min"), capture_max=("timestamp","max")).reset_index()
    g["captured_zero"]=g.answers-g.captured_positive
    g["marked_zero"]=g.answers-g.marked_positive
    save("platform_descriptives",g)
    coverage=a.groupby("query_id").platform.nunique().value_counts().sort_index().rename("queries").reset_index(name="queries").rename(columns={"platform":"covered_platforms"})
    save("query_coverage",coverage)
    profiles=(a.groupby("query_id").platform.agg(lambda x: " + ".join(sorted(x))).value_counts().rename("queries")
              .rename_axis("platforms").reset_index())
    save("query_coverage_patterns",profiles)
    diag=d.groupby(["platform","flagged"]).agg(rows=("answer_id","size"), valid_domains=("valid_domain","sum"),
        valid_urls=("valid_url","sum"), answers=("answer_id","nunique")).reset_index()
    save("citation_coverage",diag)
    return g
