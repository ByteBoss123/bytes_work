"""Site search for intimates: BM25 retrieval + LightGBM LambdaRank reranker.

Evaluation uses Amazon's human relevance judgments (ESCI: Exact / Substitute /
Complement / Irrelevant) on the official test split, so every number below is
measured against labels written by people, not by a model.
"""
import json
import re

import lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import pandas as pd

from config import DATA, INTIMATES_TERMS, OUT
from text import BM25Field, analyze, coverage

FIELD_BOOST = {"title": 3.0, "brand": 2.0, "bullets": 1.0, "desc": 0.5}  # same boosts as es/search_template.json
SEED = 7
WOMEN = {"women", "woman", "womens", "ladies", "lady", "female", "girl", "girls"}
MEN = {"men", "man", "mens", "male", "boy", "boys", "guy"}
KIDS = {"kid", "kids", "toddler", "baby", "infant", "boy", "boys", "girl", "girls", "youth", "junior", "4t", "3t", "2t"}
CATEGORY_STEMS = {t for term in INTIMATES_TERMS for t in analyze(term)}


def raw_tokens(text):
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def build_indexes(catalog):
    fields = {
        "title": catalog["product_title"],
        "brand": catalog["product_brand"],
        "bullets": catalog["product_bullet_point"],
        "desc": catalog["product_description"],
    }
    return {f: BM25Field(docs.tolist()) for f, docs in fields.items()}


def features(judged, catalog, idx):
    pos = pd.Series(np.arange(len(catalog)), index=catalog["product_id"])
    # Character n-grams catch spelling variants and run-together words
    # ("pushup", "boyshorts", "calvin+klein") that word BM25 misses.
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    title_m = char.fit_transform(catalog["product_title"].str.lower())
    rows = []
    for qid, g in judged.groupby("query_id", sort=False):
        query = g["query"].iloc[0]
        doc = pos[g["product_id"]].to_numpy()
        f = {name: idx[name].score(query, doc) for name in FIELD_BOOST}
        multi = sum(FIELD_BOOST[k] * f[k] for k in FIELD_BOOST)
        multi_rel = multi / multi.max() if multi.max() > 0 else np.zeros_like(multi)
        qv = char.transform([str(query).lower()])
        char_sim = np.asarray((title_m[doc] @ qv.T).todense()).ravel()
        q_raw = raw_tokens(query)
        q_cat = set(analyze(query)) & CATEGORY_STEMS
        for i, (_, r) in enumerate(g.iterrows()):
            t_raw = raw_tokens(r.product_title)
            t_stem = set(analyze(r.product_title))
            q_gender_w, q_gender_m = bool(q_raw & WOMEN), bool(q_raw & MEN - {"boy", "boys"})
            t_gender_w, t_gender_m = bool(t_raw & WOMEN), bool(t_raw & MEN - {"boy", "boys"})
            brand_toks = set(analyze(r.product_brand))
            color_toks = set(analyze(r.product_color))
            rows.append({
                "query_id": qid,
                "product_id": r.product_id,
                "gain": r.gain,
                "esci_label": r.esci_label,
                "split": r.split,
                **{f"bm25_{k}": float(v[i]) for k, v in f.items()},
                "bm25_multi": float(sum(FIELD_BOOST[k] * f[k][i] for k in FIELD_BOOST)),
                "bm25_multi_rel": float(multi_rel[i]),
                "char_title_sim": float(char_sim[i]),
                "cov_title": coverage(query, r.product_title),
                "cov_all": coverage(query, " ".join([r.product_title, r.product_brand,
                                                     r.product_bullet_point])),
                "category_in_title": float(bool(q_cat & t_stem)) if q_cat else 0.5,
                "gender_conflict": float((q_gender_w and t_gender_m and not t_gender_w)
                                         or (q_gender_m and t_gender_w and not t_gender_m)),
                "kids_conflict": float(bool(q_raw & KIDS) != bool(t_raw & KIDS)),
                "plus_match": float(("plus" in q_raw) == ("plus" in t_raw)),
                "pack_match": float(("pack" in q_raw) == bool(t_raw & {"pack", "pk"})),
                "brand_in_query": float(bool(brand_toks) and brand_toks <= set(analyze(query))),
                "color_in_query": float(bool(color_toks & set(analyze(query)))),
                "title_len": len(analyze(r.product_title)),
                "query_len": len(analyze(query)),
                "has_bullets": float(len(r.product_bullet_point) > 0),
                "has_desc": float(len(r.product_description) > 0),
            })
    return pd.DataFrame(rows)


FEATS = ["bm25_title", "bm25_brand", "bm25_bullets", "bm25_desc", "bm25_multi",
         "bm25_multi_rel", "char_title_sim", "cov_title", "cov_all", "category_in_title", "gender_conflict",
         "kids_conflict", "plus_match", "pack_match", "brand_in_query",
         "color_in_query", "title_len", "query_len", "has_bullets", "has_desc"]


def general_training_sample(n_queries, seed=SEED):
    """Non-intimates US train queries from ESCI, for the transfer experiment."""
    import duckdb
    from config import ESCI_EXAMPLES, ESCI_GAIN, ESCI_PRODUCTS
    pat = r"\b(" + "|".join(re.escape(t) for t in INTIMATES_TERMS) + r")\b"
    con = duckdb.connect()
    con.sql(f"select setseed({seed / 100})")
    g = con.sql(f"""
        with q as (select distinct query_id from '{ESCI_EXAMPLES}'
                   where product_locale='us' and split='train'
                     and not regexp_matches(lower(query), '{pat}')
                   order by hash(query_id + {seed}) limit {n_queries})
        select e.query_id, e.query, e.product_id, e.esci_label, e.split,
               p.product_title, p.product_brand, p.product_color,
               p.product_bullet_point, p.product_description
        from '{ESCI_EXAMPLES}' e join q using (query_id)
        join '{ESCI_PRODUCTS}' p
          on e.product_id = p.product_id and e.product_locale = p.product_locale
        where e.product_locale = 'us'""").df()
    for c in ["product_title", "product_brand", "product_color",
              "product_bullet_point", "product_description"]:
        g[c] = g[c].fillna("")
    g["gain"] = g["esci_label"].map(ESCI_GAIN)
    g["split"] = "general_train"
    return g


def ndcg_at_k(gains_in_rank_order, k=10):
    g = np.asarray(gains_in_rank_order, dtype=float)
    disc = 1 / np.log2(np.arange(2, min(k, len(g)) + 2))
    dcg = ((2 ** g[:k] - 1) * disc).sum()
    ideal = np.sort(g)[::-1]
    idcg = ((2 ** ideal[:k] - 1) * disc).sum()
    return dcg / idcg if idcg > 0 else np.nan


def per_query_metrics(df, score_col, k=10):
    out = []
    for qid, g in df.groupby("query_id", sort=False):
        # Stable tie-break by product_id so results are reproducible.
        g = g.sort_values([score_col, "product_id"], ascending=[False, True])
        top4 = g.head(4)
        out.append({"query_id": qid,
                    "ndcg10": ndcg_at_k(g["gain"].to_numpy(), k),
                    "exact_at4": (top4["esci_label"] == "E").mean(),
                    "irrelevant_at4": (top4["esci_label"] == "I").mean()})
    return pd.DataFrame(out).set_index("query_id")


def bootstrap_delta(a, b, n=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    d = (a - b).to_numpy()
    d = d[~np.isnan(d)]
    boots = rng.choice(d, size=(n, len(d)), replace=True).mean(axis=1)
    return {"mean_delta": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)),
                                                    float(np.percentile(boots, 97.5))],
            "queries_better": int((d > 0).sum()), "queries_worse": int((d < 0).sum()),
            "queries": int(len(d))}


def retrieval_recall(judged, catalog, idx, ks=(10, 50, 100)):
    """Full-catalog BM25 retrieval: how many judged Exact items land in top-K."""
    test = judged[judged["split"] == "test"]
    ids = catalog["product_id"].to_numpy()
    rec = {k: [] for k in ks}
    for _, g in test.groupby("query_id"):
        exact = set(g.loc[g["esci_label"] == "E", "product_id"])
        if not exact:
            continue
        q = g["query"].iloc[0]
        s = sum(FIELD_BOOST[f] * idx[f].score_all(q) for f in FIELD_BOOST)
        order = np.argsort(-s, kind="stable")
        for k in ks:
            rec[k].append(len(exact & set(ids[order[:k]])) / len(exact))
    return {f"recall@{k}": float(np.mean(v)) for k, v in rec.items()} | {
        "queries": len(rec[ks[0]]), "catalog_size": int(len(catalog))}


def main():
    OUT.mkdir(exist_ok=True)
    judged = pd.read_parquet(DATA / "esci_intimates_judged.parquet")
    catalog = pd.read_parquet(DATA / "esci_intimates_catalog.parquet")
    idx = build_indexes(catalog)
    X = features(judged, catalog, idx)
    X.to_parquet(DATA / "search_features.parquet", index=False)

    train, test = X[X.split == "train"].copy(), X[X.split == "test"].copy()
    rng = np.random.default_rng(SEED)
    train_q = train["query_id"].unique()
    val_q = set(rng.choice(train_q, size=int(0.2 * len(train_q)), replace=False))
    tr, va = train[~train.query_id.isin(val_q)], train[train.query_id.isin(val_q)]

    general_path = DATA / "search_features_general.parquet"
    general = pd.read_parquet(general_path) if general_path.exists() else None

    def ds(d):
        d = d.sort_values("query_id", kind="stable")
        return lgb.Dataset(d[FEATS], d["gain"], group=d.groupby("query_id", sort=False).size().to_numpy())

    params = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=0.05,
                  num_leaves=15, min_data_in_leaf=20, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambdarank_truncation_level=10,
                  seed=SEED, deterministic=True, verbose=-1)
    va = va.sort_values("query_id", kind="stable")
    candidates = {"intimates_only": tr}
    if general is not None:
        candidates["intimates_plus_general"] = pd.concat([tr, general], ignore_index=True)
    fitted, val_ndcg = {}, {}
    for name, data in candidates.items():
        m = lgb.train(params, ds(data), num_boost_round=1000, valid_sets=[ds(va)],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        fitted[name] = m
        scored = va.assign(ltr=m.predict(va[FEATS], num_iteration=m.best_iteration))
        val_ndcg[name] = float(per_query_metrics(scored, "ltr")["ndcg10"].mean())
    val_ndcg["bm25_multifield"] = float(per_query_metrics(va, "bm25_multi")["ndcg10"].mean())
    chosen = max(fitted, key=lambda k: val_ndcg[k])  # model selection on validation only
    model = fitted[chosen]
    model.save_model(str(OUT / "search_ltr_model.txt"))

    test["random"] = np.random.default_rng(SEED).random(len(test))
    test["ltr"] = model.predict(test[FEATS], num_iteration=model.best_iteration)
    res = {name: per_query_metrics(test, col) for name, col in
           [("random", "random"), ("bm25_title", "bm25_title"),
            ("bm25_multifield", "bm25_multi"), ("ltr_lambdarank", "ltr")]}
    summary = {name: r.mean().round(4).to_dict() for name, r in res.items()}

    imp = pd.Series(model.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
    metrics = {
        "test_queries": int(test["query_id"].nunique()),
        "test_pairs": int(len(test)),
        "train_queries": int(len(train_q) - len(val_q)), "val_queries": len(val_q),
        "best_iteration": int(model.best_iteration),
        "validation_ndcg10": val_ndcg,
        "chosen_training_set": chosen,
        "general_training_queries": int(general["query_id"].nunique()) if general is not None else 0,
        "ranking": summary,
        "ltr_vs_bm25_multifield_ndcg10": bootstrap_delta(res["ltr_lambdarank"]["ndcg10"],
                                                         res["bm25_multifield"]["ndcg10"]),
        "ltr_vs_bm25_multifield_irrelevant_at4": bootstrap_delta(
            res["ltr_lambdarank"]["irrelevant_at4"], res["bm25_multifield"]["irrelevant_at4"]),
        "retrieval_bm25_full_catalog": retrieval_recall(judged, catalog, idx),
        "feature_importance_gain": (imp / imp.sum()).round(4).to_dict(),
    }
    (OUT / "search_metrics.json").write_text(json.dumps(metrics, indent=2))

    qtext = judged.drop_duplicates("query_id").set_index("query_id")["query"]
    perq = pd.concat({k: v for k, v in res.items()}, axis=1)
    perq.columns = [f"{a}_{b}" for a, b in perq.columns]
    perq.insert(0, "query", qtext.reindex(perq.index))
    perq.reset_index().to_csv(OUT / "search_per_query.csv", index=False)
    print(json.dumps({k: metrics[k] for k in ["ranking", "ltr_vs_bm25_multifield_ndcg10",
                                              "ltr_vs_bm25_multifield_irrelevant_at4",
                                              "retrieval_bm25_full_catalog", "best_iteration", "validation_ndcg10", "chosen_training_set"]},
                     indent=2))
    print(imp.head(8))


if __name__ == "__main__":
    main()
