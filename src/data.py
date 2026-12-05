"""Verify upstream data and reconstruct answer, query and citation units."""
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
import hashlib
import re
import unicodedata

import numpy as np
import pandas as pd
import tldextract
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

RAW = Path("data/raw")
OUT = Path("outputs/tables")
DERIVED = Path("data/processed")
SEED = 20261205
KEY = ["snapshot_id", "platform", "query", "country"]
TRACKING = {"gclid", "fbclid", "msclkid", "mc_cid", "mc_eid", "ved"}
TEMPLATES = re.compile(
    r"^(?:top \d+ |what (?:are|is|causes) |how (?:to|do i) |most common |"
    r"warning signs of |side effects of |symptoms of |causes of |benefits of |"
    r"advantages of |disadvantages of |pros and cons of |step by step guide to |"
    r"best |worst |common mistakes (?:in|when) |beginner(?:'s|s)? guide to |tips for |"
    r"complete guide to |everything you need to know about |importance of |"
    r"how much does |what happens if |difference between )"
)


def save(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    return frame


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def family(text):
    key = normalized(text).strip(" ?.!")
    for _ in range(3):
        key = TEMPLATES.sub("", key)
        key = re.sub(r"\s+(?:in 20\d\d|for beginners|step by step|explained|examples?)$", "", key)
    key = re.sub(r"[^\w]+", " ", key).strip()
    return key or normalized(text)


def normalize_urls(links):
    psl = tldextract.TLDExtract(cache_dir=None, suffix_list_urls=())

    @lru_cache(maxsize=160000)
    def parse(value):
        if not isinstance(value, str):
            return None, None
        try:
            u = urlsplit(value.strip())
            if u.scheme not in {"http","https"} or not u.hostname or any(x.isspace() for x in u.hostname):
                return None, None
            host = u.hostname.encode("idna").decode("ascii").lower().rstrip(".")
            domain = psl(host).top_domain_under_public_suffix or None
            keep = [(k,v) for k,v in parse_qsl(u.query,keep_blank_values=True)
                    if not (k.lower().startswith("utm_") or k.lower() in TRACKING)]
            netloc = host
            if u.port and (u.scheme,u.port) not in {("http",80),("https",443)}:
                netloc += f":{u.port}"
            return urlunsplit((u.scheme, netloc, u.path or "/", urlencode(sorted(keep)), "")), domain
        except (UnicodeError, ValueError):
            return None, None

    return pd.DataFrame(links.map(parse).tolist(), columns=["url", "registered_domain"], index=links.index)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def analyze():
    DERIVED.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = pd.read_csv("data/source_manifest.csv")
    for row in manifest.itertuples():
        file = RAW / row.filename
        assert file.stat().st_size == row.bytes and digest(file) == row.sha256, row.filename
    sets = {n:pd.read_csv(RAW/f"{n}.csv",low_memory=False) for n in ["answers","citations","queries","serp","source_pages"]}
    audit = []
    fields = []
    for name, df in sets.items():
        audit.append((name,len(df),len(df.columns),int(df.duplicated().sum()),int(df.isna().sum().sum())))
        fields.extend((name,key,str(df[key].dtype),int(df[key].isna().sum()),int(df[key].nunique())) for key in df)
    save("raw_audit",pd.DataFrame(audit,columns=["file","rows","columns","duplicates","missing_cells"]))
    save("field_audit",pd.DataFrame(fields,columns=["file","field","dtype","missing","distinct"]))
    a=sets["answers"].sort_values(["query","platform"]).reset_index(drop=True)
    raw=sets["citations"]
    assert not a.duplicated(KEY).any() and not a.duplicated(["query","platform"]).any()
    assert not raw.duplicated(KEY+["citation_index"]).any()
    a["answer_id"]=np.arange(len(a))
    q=a[["query"]].drop_duplicates().reset_index(drop=True).rename_axis("query_id").reset_index()
    q["normalized"]=q["query"].map(normalized)
    q["family"]=q["query"].map(family)
    # Descriptive topic blocks. This representation is never used by the predictive pipeline.
    v=TfidfVectorizer(stop_words="english",min_df=3,ngram_range=(1,2),max_features=7500)
    x=v.fit_transform(q.normalized)
    svd=TruncatedSVD(n_components=45,random_state=SEED)
    z=svd.fit_transform(x)
    km=KMeans(n_clusters=12,random_state=SEED,n_init=12)
    q["topic"]=km.fit_predict(z)
    top=np.asarray(v.get_feature_names_out())
    keywords=[]
    for topic in sorted(q.topic.unique()):
        avg=np.asarray(x[q.topic.eq(topic).to_numpy()].mean(axis=0)).ravel()
        keywords.append((topic,int(q.topic.eq(topic).sum()),", ".join(top[avg.argsort()[-10:][::-1]])))
    save("topics",pd.DataFrame(keywords,columns=["topic","questions","keywords"]))
    a=a.merge(q[["query_id","query","family","topic"]],on="query",validate="many_to_one")
    c=raw.merge(a[KEY+["answer_id","query_id"]],on=KEY,how="left",validate="many_to_one",indicator=True)
    assert c._merge.eq("both").all()
    n=c.groupby("answer_id").size().reindex(a.answer_id,fill_value=0).to_numpy()
    assert np.array_equal(n,a.citation_count.to_numpy())
    c=c.join(normalize_urls(c.citation_url_clean))
    # The upstream field is a strict inclusion rule, not proof of what appeared on screen.
    c["marked"]=c.cited_flag.eq(True)
    flags=c.groupby("platform").agg(links=("cited_flag","size"),true_flags=("marked","sum"),unknown_flags=("cited_flag",lambda s:s.isna().sum())).reset_index()
    coverage=a.groupby("platform").agg(answers=("answer_id","size"),raw_link_answers=("citation_count",lambda x:x.gt(0).sum()))
    valid=c.loc[c.marked&c.registered_domain.notna()]
    mark=valid.groupby("platform").answer_id.nunique()
    coverage["marked_answers"]=mark
    coverage=coverage.fillna(0).reset_index().merge(flags,on="platform",validate="one_to_one")
    save("coverage",coverage)
    save("integrity",pd.DataFrame([dict(questions=len(q),families=q.family.nunique(),answers=len(a),raw_links=len(raw),
        matched_link_rows=int(c._merge.eq("both").sum()),reconciled_answers=int((n==a.citation_count.to_numpy()).sum()),
        snapshot_id_duplicate_rows=int(a.snapshot_id.duplicated().sum()),bad_domain_rows=int(c.registered_domain.isna().sum()),
        aux_question_matches=int(q["query"].isin(sets["queries"]["query"]).sum()),
        country_missing=int(a.country.isna().sum()),start_utc=a.timestamp.min(),end_utc=a.timestamp.max())]))
    save("platforms_per_question",a.groupby("query_id").platform.nunique().value_counts().sort_index().rename("questions").rename_axis("platforms").reset_index())
    q.to_parquet(DERIVED/"queries.parquet",index=False)
    a.to_parquet(DERIVED/"answers.parquet",index=False)
    c[["answer_id","query_id","platform","citation_index","citation_url_clean","url","registered_domain","marked"]].to_parquet(DERIVED/"links.parquet",index=False)
    np.save(DERIVED/"topic_coordinates.npy",z)
    print(len(q),len(a),len(c),flush=True)


if __name__=="__main__":
    analyze()
