"""Fit-risk model: will this renter report the item as small, true-to-size or large?

Two variants on the same real Rent the Runway orders:
  * with_size    - knows the size the customer picked (size-advice use case:
                   "you picked 8, people built like you said it runs small").
  * without_size - body profile + item history only (used to rerank
                   recommendations before a size has been chosen).
Item statistics are computed only from orders before each split's cutoff, and
training rows use leave-one-out item statistics (no label leakage).
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

CUP_ORDER = {"aa": 0, "a": 1, "b": 2, "c": 3, "d": 4, "d+": 5, "dd": 5,
             "ddd/e": 6, "f": 7, "g": 8, "h": 9, "i": 10, "j": 11}
BODY_TYPES = ["hourglass", "athletic", "pear", "petite", "full bust",
              "straight & narrow", "apple"]
LABELS = ["small", "fit", "large"]
SEED = 7


def user_frame(d):
    out = d[["height_in", "weight_lbs", "band", "age"]].astype(float).copy()
    out["cup_ord"] = d["cup"].map(CUP_ORDER).astype(float)
    out["body_type"] = pd.Categorical(d["body_type"], categories=BODY_TYPES).codes
    return out


def item_stats(hist):
    """Per-item fit history and the body profile of renters who said 'fit'."""
    h = hist.assign(cup_ord=hist["cup"].map(CUP_ORDER), small=(hist.fit == "small"),
                    large=(hist.fit == "large"))
    g = h.groupby("item_id")
    st = pd.DataFrame({
        "item_n": g.size(),
        "item_small_share": g["small"].mean(),
        "item_large_share": g["large"].mean(),
        "item_size_mean": g["size"].mean(),
    })
    fit_only = h[h.fit == "fit"].groupby("item_id")
    for c in ["weight_lbs", "height_in", "band", "cup_ord"]:
        st[f"item_fit_{c}"] = fit_only[c].mean()
    # Shrink small/large shares toward the global rate for thinly-rented items.
    k = 20
    for c, glob in [("item_small_share", h["small"].mean()), ("item_large_share", h["large"].mean())]:
        st[c] = (st[c] * st["item_n"] + glob * k) / (st["item_n"] + k)
    cat = hist.drop_duplicates("item_id").set_index("item_id")["category"]
    st["category"] = cat.reindex(st.index)
    return st


def loo_item_stats(orders, k=20):
    """Item stats for training rows with each row's own order left out,
    so the model never sees its own label through the item features."""
    h = orders.assign(cup_ord=orders["cup"].map(CUP_ORDER),
                      small=(orders.fit == "small").astype(float),
                      large=(orders.fit == "large").astype(float),
                      isfit=(orders.fit == "fit").astype(float)).reset_index(drop=True)
    g = h.groupby("item_id")
    n = g["small"].transform("size") - 1
    out = pd.DataFrame(index=h.index)
    out["item_n"] = n.where(n > 0)
    for c, glob in [("small", h["small"].mean()), ("large", h["large"].mean())]:
        s_ = g[c].transform("sum") - h[c]
        out[f"item_{c}_share"] = (s_ + glob * k) / (n + k)
    size_sum = g["size"].transform("sum") - h["size"]
    out["item_size_mean"] = (size_sum / n).where(n > 0)
    nfit = g["isfit"].transform("sum") - h["isfit"]
    for c in ["weight_lbs", "height_in", "band", "cup_ord"]:
        v = h[c].where(h["isfit"] == 1)
        tot = v.groupby(h["item_id"]).transform("sum") - v.fillna(0)
        cnt = v.notna().groupby(h["item_id"]).transform("sum") - v.notna()
        out[f"item_fit_{c}"] = (tot / cnt).where(cnt > 0)
    out["category"] = h["category"]
    return out[["item_n", "item_small_share", "item_large_share", "item_size_mean",
                "item_fit_weight_lbs", "item_fit_height_in", "item_fit_band",
                "item_fit_cup_ord", "category"]]


def design(orders, stats, with_size, categories, loo=False):
    u = user_frame(orders).reset_index(drop=True)
    it = loo_item_stats(orders) if loo else stats.reindex(orders["item_id"]).reset_index(drop=True)
    X = pd.concat([u, it.drop(columns=["category"])], axis=1)
    X["category"] = pd.Categorical(it["category"], categories=categories).codes
    for c in ["weight_lbs", "height_in", "band", "cup_ord"]:
        X[f"diff_{c}"] = X[c] - X[f"item_fit_{c}"]
    if with_size:
        X["size"] = orders["size"].to_numpy(dtype=float)
        X["size_vs_item"] = X["size"] - X["item_size_mean"]
    return X


def fit_and_eval(train, test, with_size, valid_frac=0.15):
    stats = item_stats(train)
    cats = sorted(train["category"].dropna().unique())
    # Inner time split for early stopping (last 15% of training orders).
    train = train.sort_values("review_date")
    cut = int(len(train) * (1 - valid_frac))
    tr, va = train.iloc[:cut], train.iloc[cut:]
    st_tr = item_stats(tr)
    y = lambda d: d["fit"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    params = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
                  bagging_freq=1, seed=SEED, deterministic=True, verbose=-1)
    m = lgb.train(params, lgb.Dataset(design(tr, st_tr, with_size, cats, loo=True), y(tr)),
                  num_boost_round=2000,
                  valid_sets=[lgb.Dataset(design(va, st_tr, with_size, cats), y(va))],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    best = m.best_iteration
    # Refit on all training orders with full-history item stats, same rounds.
    m = lgb.train(params, lgb.Dataset(design(train, stats, with_size, cats, loo=True), y(train)),
                  num_boost_round=best)
    Xte = design(test, stats, with_size, cats)
    p = m.predict(Xte)
    yt = y(test)
    misfit = (yt != 1).astype(int)
    p_misfit = 1 - p[:, 1]
    # Baseline: the item's own historical small/large rate (what a PDP badge shows).
    base = np.c_[Xte["item_small_share"], 1 - Xte["item_small_share"] - Xte["item_large_share"],
                 Xte["item_large_share"]]
    base = np.nan_to_num(base, nan=1 / 3)
    base = base / base.sum(axis=1, keepdims=True)
    known = Xte["item_n"].notna().to_numpy()
    res = {
        "test_orders": int(len(test)),
        "test_orders_known_item": int(known.sum()),
        "best_rounds": int(best),
        "misfit_auc_model": float(roc_auc_score(misfit[known], p_misfit[known])),
        "misfit_auc_item_history": float(roc_auc_score(misfit[known], 1 - base[known, 1])),
        "logloss_model": float(log_loss(yt[known], p[known], labels=[0, 1, 2])),
        "logloss_item_history": float(log_loss(yt[known], base[known], labels=[0, 1, 2])),
        "direction_auc_small_vs_large_model": float(roc_auc_score(
            (yt[known & (yt != 1)] == 0), p[known & (yt != 1), 0] - p[known & (yt != 1), 2])),
        "direction_auc_small_vs_large_item_history": float(roc_auc_score(
            (yt[known & (yt != 1)] == 0), base[known & (yt != 1), 0] - base[known & (yt != 1), 2])),
    }
    imp = pd.Series(m.feature_importance("gain"), index=m.feature_name()).sort_values(ascending=False)
    return m, stats, cats, res, (imp / imp.sum()).round(4)
