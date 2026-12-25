"""Write Tableau .hyper extracts (one table each) for the dashboard.

  search_per_query.hyper   NDCG@10 / Exact@4 / Irrelevant@4 per test query and ranker
  recs_by_segment.hyper    hit / NDCG / fit-hit / expected misfit by policy x segment
  fit_tradeoff.hyper       validation sweep of the fit penalty (accuracy vs misfit)
  fit_calibration.hyper    predicted vs actual misfit by risk decile (test orders)
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from tableauhyperapi import (Connection, CreateMode, HyperProcess, Inserter, SqlType,
                             TableDefinition, TableName, Telemetry)

import fit_model as fm
from config import DATA, OUT

TAB = OUT / "tableau"


def sqltype(s):
    if pd.api.types.is_integer_dtype(s):
        return SqlType.big_int()
    if pd.api.types.is_float_dtype(s):
        return SqlType.double()
    return SqlType.text()


def write_hyper(df, name):
    TAB.mkdir(exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)
    path = TAB / f"{name}.hyper"
    with HyperProcess(Telemetry.DO_NOT_SEND_USAGE_DATA_TO_TABLEAU) as hp, \
            Connection(hp.endpoint, str(path), CreateMode.CREATE_AND_REPLACE) as con:
        con.catalog.create_schema("Extract")
        t = TableDefinition(TableName("Extract", "Extract"),
                            [TableDefinition.Column(c, sqltype(df[c])) for c in df.columns])
        con.catalog.create_table(t)
        rows = [[None if (isinstance(v, float) and np.isnan(v)) else
                 (v.item() if hasattr(v, "item") else v) for v in r]
                for r in df.itertuples(index=False)]
        with Inserter(con, t) as ins:
            ins.add_rows(rows)
            ins.execute()
        n = con.execute_scalar_query("select count(*) from \"Extract\".\"Extract\"")
    assert n == len(df), (name, n, len(df))
    return n


def main():
    out = {}
    pq = pd.read_csv(OUT / "search_per_query.csv")
    long = []
    for ranker in ["random", "bm25_title", "bm25_multifield", "ltr_lambdarank"]:
        long.append(pq[["query_id", "query"]].assign(
            ranker=ranker, ndcg10=pq[f"{ranker}_ndcg10"], exact_at4=pq[f"{ranker}_exact_at4"],
            irrelevant_at4=pq[f"{ranker}_irrelevant_at4"]))
    out["search_per_query"] = write_hyper(pd.concat(long, ignore_index=True), "search_per_query")

    m = json.load(open(OUT / "recs_metrics.json"))
    rows = [{"policy": p, "segment": s, **v} for p, segs in m["test"].items() for s, v in segs.items()]
    out["recs_by_segment"] = write_hyper(pd.DataFrame(rows), "recs_by_segment")

    trade = []
    for seg, stem in [("first_time", m["chosen_on_validation"]["first_time"]["accuracy"]),
                      ("returning", m["chosen_on_validation"]["returning"]["accuracy"])]:
        g = pd.read_csv(OUT / f"recs_validation_grid_{seg}.csv")
        g = g[g.policy.str.startswith(stem.rsplit("_a", 1)[0] + "_a")].copy()
        g["fit_penalty_alpha"] = g.policy.str.rsplit("_a", n=1).str[1].astype(float)
        trade.append(g.assign(segment=seg))
    out["fit_tradeoff"] = write_hyper(pd.concat(trade, ignore_index=True), "fit_tradeoff")

    d = pd.read_parquet(DATA / "rtr_orders.parquet")
    cut = pd.Timestamp("2017-07-01")
    train, test = d[d.review_date < cut], d[d.review_date >= cut]
    stats = fm.item_stats(train)
    cats = sorted(train["category"].dropna().unique())
    model = lgb.Booster(model_file=str(OUT / "fit_model_with_size.txt"))
    X = fm.design(test, stats, True, cats)
    known = X["item_n"].notna().to_numpy()
    p = 1 - model.predict(X)[known, 1]
    y = (test["fit"].to_numpy() != "fit")[known].astype(float)
    cal = pd.DataFrame({"p": p, "y": y})
    cal["risk_decile"] = pd.qcut(cal["p"], 10, labels=False) + 1
    cal = cal.groupby("risk_decile").agg(orders=("y", "size"), predicted_misfit=("p", "mean"),
                                         actual_misfit=("y", "mean")).reset_index()
    out["fit_calibration"] = write_hyper(cal, "fit_calibration")
    print(json.dumps(out, indent=2))
    print(cal.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
