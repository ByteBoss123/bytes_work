"""Index the intimates catalog into a live ElasticSearch cluster and evaluate it.

Usage:  ES_URL=http://localhost:9200 python es_eval.py

Measures, on the ESCI test queries:
  * full-catalog retrieval recall@10/50/100 of human-labelled Exact products
  * NDCG@10 of ElasticSearch BM25 ordering on each query's judged pool
  * NDCG@10 after the LightGBM reranker re-orders ElasticSearch's results
and checks agreement with the offline BM25 implementation in text.py.
"""
import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from elasticsearch import Elasticsearch, helpers
from scipy.stats import spearmanr

from config import DATA, OUT
from search_ranking import FEATS, bootstrap_delta, per_query_metrics

INDEX = "intimates_catalog"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    es = Elasticsearch(os.environ.get("ES_URL", "http://localhost:9200"), request_timeout=120)
    info = es.info()
    catalog = pd.read_parquet(DATA / "esci_intimates_catalog.parquet")
    judged = pd.read_parquet(DATA / "esci_intimates_judged.parquet")
    feats = pd.read_parquet(DATA / "search_features.parquet")
    query_body = json.load(open(os.path.join(ROOT, "es", "search_query.json")))
    fields = query_body["query"]["multi_match"]["fields"]

    if es.indices.exists(index=INDEX):
        es.indices.delete(index=INDEX)
    es.indices.create(index=INDEX, body=json.load(open(os.path.join(ROOT, "es", "index_mapping.json"))))
    t0 = time.time()
    actions = ({"_index": INDEX, "_id": r.product_id,
                "_source": {"product_id": r.product_id, "title": r.product_title,
                            "brand": r.product_brand, "color": r.product_color,
                            "bullets": r.product_bullet_point,
                            "description": r.product_description}}
               for r in catalog.itertuples())
    ok, _ = helpers.bulk(es, actions, chunk_size=1000)
    es.indices.refresh(index=INDEX)
    index_secs = time.time() - t0
    count = es.count(index=INDEX)["count"]

    test = judged[judged.split == "test"]
    rec = {10: [], 50: [], 100: []}
    pool_rows, latencies = [], []
    for qid, g in test.groupby("query_id"):
        q = g["query"].iloc[0]
        body = {"size": 100, "query": {"multi_match": {"query": q, "type": "most_fields", "fields": fields}},
                "_source": False}
        t = time.perf_counter()
        hits = es.search(index=INDEX, body=body)["hits"]["hits"]
        latencies.append((time.perf_counter() - t) * 1000)
        ids = [h["_id"] for h in hits]
        exact = set(g.loc[g.esci_label == "E", "product_id"])
        if exact:
            for k in rec:
                rec[k].append(len(exact & set(ids[:k])) / len(exact))
        # Judged-pool scoring: BM25 score from ES for every judged product.
        pool = g["product_id"].tolist()
        pbody = {"size": len(pool), "query": {"bool": {
            "must": {"multi_match": {"query": q, "type": "most_fields", "fields": fields}},
            "filter": {"ids": {"values": pool}}}}, "_source": False}
        sc = {h["_id"]: h["_score"] for h in es.search(index=INDEX, body=pbody)["hits"]["hits"]}
        for pid in pool:
            pool_rows.append({"query_id": qid, "product_id": pid, "es_bm25": sc.get(pid, 0.0)})

    pool = pd.DataFrame(pool_rows).merge(
        feats[feats.split == "test"], on=["query_id", "product_id"], how="left")
    model = lgb.Booster(model_file=str(OUT / "search_ltr_model.txt"))
    pool["ltr"] = model.predict(pool[FEATS])
    m_es = per_query_metrics(pool, "es_bm25")
    m_local = per_query_metrics(pool, "bm25_multi")
    m_ltr = per_query_metrics(pool, "ltr")
    rho = spearmanr(pool["es_bm25"], pool["bm25_multi"]).statistic

    out = {
        "elasticsearch_version": info["version"]["number"],
        "documents_indexed": int(count), "bulk_index_seconds": round(index_secs, 2),
        "test_queries": int(test["query_id"].nunique()),
        "retrieval_recall": {f"recall@{k}": float(np.mean(v)) for k, v in rec.items()},
        "search_latency_ms": {"p50": float(np.percentile(latencies, 50)),
                              "p95": float(np.percentile(latencies, 95))},
        "pool_ndcg10": {"es_bm25": float(m_es["ndcg10"].mean()),
                        "offline_bm25": float(m_local["ndcg10"].mean()),
                        "es_bm25_then_ltr": float(m_ltr["ndcg10"].mean())},
        "pool_irrelevant_at4": {"es_bm25": float(m_es["irrelevant_at4"].mean()),
                                "es_bm25_then_ltr": float(m_ltr["irrelevant_at4"].mean())},
        "ltr_vs_es_bm25_ndcg10": bootstrap_delta(m_ltr["ndcg10"], m_es["ndcg10"]),
        "spearman_es_vs_offline_bm25_scores": float(rho),
    }
    (OUT / "es_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
