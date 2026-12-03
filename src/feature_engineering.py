"""Query-only features and descriptive lexical, topic and semantic experiments."""
from pathlib import Path
import re
import sys
import hashlib

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import save_npz
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, NMF, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from src.common import CONFIG, DATA, FEATURES, INTERIM, MODELS, SEED, frame, note, parquet, save

BASE_NUMERIC = ["query_length","word_count","avg_word_length","vocabulary_richness","question_mark",
                "named_entities","numeric_entities","query_complexity"]
TYPES = {"compare":r"\bvs\b|versus|differen|\bcompare", "how":r"^how\b|guide to|step by step|tips for",
         "ranking":r"^best\b|^top\b|^worst\b", "effects":r"symptom|side effect|advantage|benefit|disadvantage|pros and cons|warning sign",
         "definition":r"^what\b|meaning of|explained", "cause":r"^why\b|causes of|what causes"}


def static():
    q = frame(DATA,"answer_panel")[["query_id","query","query_norm","query_family"]].drop_duplicates("query_id").sort_values("query_id").reset_index(drop=True)
    try:
        from nltk.tokenize import wordpunct_tokenize
        tokens = [[t for t in wordpunct_tokenize(v) if any(c.isalnum() for c in t)] for v in q.query_norm]
        tokenizer = "NLTK wordpunct"
    except ImportError:
        tokens = [re.findall(r"\b\w+\b",v) for v in q.query_norm]
        tokenizer = "regex fallback"
    try:
        sys.path.append(str(Path(".nlp_tools").resolve()))
        import spacy
        nlp = spacy.load("en_core_web_sm",disable=["tagger","parser","lemmatizer","attribute_ruler"])
        q["named_entities"] = [len(x.ents) for x in nlp.pipe(q["query"],batch_size=128)]
        ner = "spaCy en_core_web_sm 3.8.0"
    except (ImportError,OSError,ValueError,RuntimeError) as exc:
        q["named_entities"] = np.nan
        ner = str(exc)
    q["query_length"]=q["query"].str.len()
    q["word_count"]=list(map(len,tokens))
    q["avg_word_length"]=[np.mean(list(map(len,t))) if t else 0 for t in tokens]
    q["vocabulary_richness"]=[len(set(t))/len(t) if t else 0 for t in tokens]
    q["question_mark"]=q["query"].str.contains(r"[?？]",regex=True).astype(int)
    q["numeric_entities"]=q["query"].str.count(r"\b\d[\d.,]*\b")
    q["query_complexity"]=q.word_count+2*q.query_norm.str.count(r"\b(?:and|or|versus|while|because|although|if|but)\b")
    q["question_type"]=q.query_norm.map(lambda s:next((k for k,v in TYPES.items() if re.search(v,s)),"other"))
    q["script"]=q["query"].map(lambda s:"non_latin" if re.search(r"[\u3400-\u9fff\u0400-\u04ff\u0600-\u06ff\u3040-\u30ff\uac00-\ud7af]",s) else "latin_or_other")
    note("nlp_methods",{"tokenizer":tokenizer,"NER":ner,"language":"English query templates; script audit by Unicode, not a general language classifier"})
    save("query_language_script",q.groupby("script").size().rename("queries").reset_index())
    save("query_word_frequency",pd.Series([w for row in tokens for w in row]).value_counts().head(1000).rename("count").rename_axis("word").reset_index())
    return q


def topics(q):
    texts=q.query_norm
    grid=[]
    for kind in ("word","char"):
        for ngrams in ((1,1),(2,2),(1,2)):
            v=TfidfVectorizer(analyzer=kind,ngram_range=ngrams,min_df=2,sublinear_tf=True,max_features=10000)
            x=v.fit_transform(texts)
            dim=min(300,x.shape[1]-1)
            svd=TruncatedSVD(n_components=dim,n_iter=4,random_state=SEED).fit(x)
            for requested in (50,100,200,300):
                grid.append((kind,str(ngrams),x.shape[1],requested,min(requested,dim),
                             svd.explained_variance_ratio_[:requested].sum()))
            if kind=="word" and ngrams==(1,2):
                save_npz(FEATURES/"query_tfidf.npz",x)
                np.save(FEATURES/"query_tfidf_svd.npy",svd.transform(x).astype("float32"))
                joblib.dump((v,svd),MODELS/"descriptive_tfidf_svd.joblib")
    save("tfidf_dimension_grid",pd.DataFrame(grid,columns=["analyzer","ngrams","features","requested_dim","fitted_dim","variance_retained"]))
    v=CountVectorizer(stop_words="english",min_df=4,max_features=2800)
    counts=v.fit_transform(texts)
    binary=counts.copy().astype(float); binary.data[:]=1
    tfidf=TfidfVectorizer(vocabulary=v.vocabulary_,stop_words="english",sublinear_tf=True).fit_transform(texts)
    svd=TruncatedSVD(n_components=50,random_state=SEED)
    z=normalize(svd.fit_transform(tfidf))
    sample=np.random.default_rng(SEED).choice(len(q),850,replace=False)
    vocab=v.get_feature_names_out()
    rows,keys,assignments,estimators=[],[],{},{}
    for method in ("LDA","NMF","KMeans"):
        for k in CONFIG["topic_k"]:
            if method=="LDA":
                model=LatentDirichletAllocation(n_components=k,learning_method="online",max_iter=10,random_state=SEED)
                lab=model.fit_transform(counts).argmax(1); weights=model.components_
            elif method=="NMF":
                model=NMF(n_components=k,init="nndsvda",max_iter=220,random_state=SEED)
                lab=model.fit_transform(tfidf).argmax(1); weights=model.components_
            else:
                model=KMeans(n_clusters=k,n_init=8,random_state=SEED)
                lab=model.fit_predict(z)
                weights=np.vstack([np.asarray(tfidf[lab==i].mean(axis=0)).ravel() for i in range(k)])
            coherence=[]
            for i,vals in enumerate(weights.argsort(1)[:,-10:][:,::-1]):
                b=binary[:,vals]; co=(b.T@b).toarray()/len(q); prob=co.diagonal()
                r,c=np.triu_indices(len(vals),1); joint=co[r,c]
                with np.errstate(divide="ignore",invalid="ignore"):
                    npmi=np.where(joint>0,np.log(joint/(prob[r]*prob[c]))/-np.log(joint),-1)
                coherence.append(np.nanmean(npmi))
                keys.append((method,k,i,", ".join(vocab[vals]),coherence[-1]))
            sil=silhouette_score(z[sample],lab[sample],metric="cosine")
            rows.append((method,k,sil,np.mean(coherence),np.bincount(lab,minlength=k).min()))
            assignments[(method,k)]=lab; estimators[(method,k)]=model
    tab=pd.DataFrame(rows,columns=["method","k","silhouette","mean_npmi","smallest_topic"])
    tab["selection_score"]=(tab.silhouette.rank(pct=True)+tab.mean_npmi.rank(pct=True))/2
    best=tab.loc[tab.smallest_topic.ge(25)].sort_values("selection_score",ascending=False).iloc[0]
    chosen=(best.method,int(best.k))
    q["topic"]=assignments[chosen]
    save("topic_model_grid",tab)
    save("topic_keywords",pd.DataFrame(keys,columns=["method","k","topic","keywords","npmi"]))
    save("topic_selection",pd.DataFrame([best]))
    save("query_topic_assignments",q[["query_id","query","query_family","topic","question_type"]])
    joblib.dump({"vectorizer":v,"svd":svd,"estimator":estimators[chosen],"method":best.method},MODELS/"descriptive_topic_model.joblib")
    return parquet(FEATURES,"query_features",q)


def semantic(q):
    directory=Path(".runtime/models/all-MiniLM-L6-v2")
    info={"model":"sentence-transformers/all-MiniLM-L6-v2","source":"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"}
    try:
        if not (directory/"model.safetensors").is_file():
            raise FileNotFoundError("Model weights not available")
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(3)
        model=SentenceTransformer(str(directory),device="cpu",local_files_only=True)
        x=model.encode(q["query"].tolist(),batch_size=96,normalize_embeddings=True,show_progress_bar=False)
        np.save(FEATURES/"query_embeddings.npy",x)
        with (directory/"model.safetensors").open("rb") as stream:
            info.update(status="executed",weights_sha256=hashlib.file_digest(stream,"sha256").hexdigest(),dimensions=x.shape[1])
    except (ImportError,OSError,RuntimeError,ValueError,AttributeError) as exc:
        info.update(status="TF-IDF fallback",error=str(exc))
        x=normalize(np.load(FEATURES/"query_tfidf_svd.npy")[:,:64])
    z=TruncatedSVD(n_components=min(48,x.shape[1]-1),random_state=SEED).fit_transform(x)
    np.save(FEATURES/"query_semantic_svd_descriptive.npy",z.astype("float32"))
    np.save(FEATURES/"query_semantic_similarity.npy",(x@x.T).astype("float16"))
    save("query_semantic_clusters",q[["query_id"]].assign(semantic_cluster=KMeans(n_clusters=8,n_init=8,random_state=SEED).fit_predict(z)))
    note("sentence_embedding",info)
    return info


@threadpool_limits.wrap(limits=3)
def analyze():
    q=topics(static())
    semantic(q)
    parquet(FEATURES,"domain_features",frame(DATA,"domain_summary"))
    c=frame(INTERIM,"cleaned_citations")
    parquet(FEATURES,"citation_features",c[["citation_id","answer_id","query_id","platform","source_domain","url","citation_index","flagged","valid_domain"]])
    return q
