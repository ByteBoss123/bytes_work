"""Train/evaluate the fit-risk models on the 2017-07-01 time split and save metrics."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import fit_model as fm
from config import DATA, OUT

SEED = 7


def paired_auc_ci(y, a, b, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        deltas.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return [float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))]


def main():
    d = pd.read_parquet(DATA / "rtr_orders.parquet")
    cut = pd.Timestamp("2017-07-01")
    train, test = d[d.review_date < cut], d[d.review_date >= cut]
    out = {"cutoff": str(cut.date()), "train_orders": int(len(train))}
    for with_size in [True, False]:
        m, stats, cats, res, imp = fm.fit_and_eval(train, test, with_size)
        X = fm.design(test, stats, with_size, cats)
        known = X["item_n"].notna().to_numpy()
        y = (test["fit"].to_numpy() != "fit").astype(int)[known]
        p_model = 1 - m.predict(X)[known, 1]
        p_hist = (X["item_small_share"] + X["item_large_share"]).to_numpy()[known]
        res["misfit_auc_delta_ci95"] = paired_auc_ci(y, p_model, p_hist)
        res["top_features"] = imp.head(8).to_dict()
        key = "with_chosen_size" if with_size else "profile_only"
        out[key] = res
        if with_size:
            m.save_model(str(OUT / "fit_model_with_size.txt"))
            # Size-advice view: of renters the model flags as most likely to get
            # a bad fit (top 10% risk), how many actually reported small/large?
            thr = np.quantile(p_model, 0.9)
            flag = p_model >= thr
            out["size_advice_top10pct"] = {
                "misfit_rate_flagged": float(y[flag].mean()),
                "misfit_rate_all": float(y.mean()),
                "lift": float(y[flag].mean() / y.mean()),
                "item_history_top10pct_misfit_rate": float(
                    y[p_hist >= np.quantile(p_hist, 0.9)].mean()),
            }
    (OUT / "fit_metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
