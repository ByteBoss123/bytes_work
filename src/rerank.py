"""Baselines, LightGBM LambdaRank reranker, cold-start, segment and retrieval evaluation.

Protocol: dev users are split into two disjoint halves by a hash of the user id.
Half 0 trains the reranker (with an inner user split for early stopping). Every reported number is on half 1.
"""
import json, pickle, zlib
from pathlib import Path
import numpy as np
import lightgbm as lgb
from metrics import evaluate, paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]

NEURAL = ["s_tr", "z_tr", "rk_tr", "s_mp", "z_mp", "rk_mp"]
OTHER = ["log_clicks", "log_shows", "ctr", "is_new", "cat_aff", "sub_aff", "ent_cos", "log_hist"]


def pct_rank(x):
    r = np.argsort(np.argsort(-x, kind="stable"), kind="stable")
    return r / max(len(x) - 1, 1)


def build(d, rows, sc_tr, sc_mp):
    clicks, shows = d["train_clicks"], d["train_shows"]
    cat, sub, ent, has_ent = d["cat"], d["sub"], d["ent"], d["has_ent"]
    groups = []
    for r, a, b in zip(rows, sc_tr, sc_mp):
        c = r["cands"]; h = r["hist"]
        hc = np.bincount(cat[h], minlength=d["n_cat"]) / max(len(h), 1)
        hs = np.bincount(sub[h], minlength=d["n_sub"]) / max(len(h), 1)
        he = ent[h][has_ent[h]].mean(0) if has_ent[h].any() else np.zeros(100, np.float32)
        ce = ent[c]
        cos = (ce @ he) / (np.linalg.norm(ce, axis=1) * np.linalg.norm(he) + 1e-8)
        f = {
            "s_tr": a, "z_tr": (a - a.mean()) / (a.std() + 1e-6), "rk_tr": pct_rank(a),
            "s_mp": b, "z_mp": (b - b.mean()) / (b.std() + 1e-6), "rk_mp": pct_rank(b),
            "log_clicks": np.log1p(clicks[c]), "log_shows": np.log1p(shows[c]),
            "ctr": (clicks[c] + 1) / (shows[c] + 20), "is_new": (shows[c] == 0).astype(np.float32),
            "cat_aff": hc[cat[c]], "sub_aff": hs[sub[c]], "ent_cos": np.where(has_ent[c], cos, 0.0),
            "log_hist": np.full(len(c), np.log1p(len(h))),
        }
        groups.append({"uid": r["uid"], "labels": r["labels"].astype(int), "cands": c, "hist_len": len(h), **f,
                       "popularity": clicks[c] + 1e-3 * shows[c],
                       "category": hc[cat[c]] + 1e-3 * hs[sub[c]] + 1e-6 * clicks[c]})
    return groups


def matrix(groups, cols):
    X = np.concatenate([np.column_stack([g[k] for k in cols]) for g in groups])
    y = np.concatenate([g["labels"] for g in groups])
    return X, y, [len(g["labels"]) for g in groups]


def fit_ranker(train_g, cols):
    inner = np.array([zlib.crc32(g["uid"].encode()) % 5 == 0 for g in train_g])
    tr = [g for g, v in zip(train_g, inner) if not v]; va = [g for g, v in zip(train_g, inner) if v]
    Xt, yt, gt = matrix(tr, cols); Xv, yv, gv = matrix(va, cols)
    m = lgb.LGBMRanker(objective="lambdarank", n_estimators=1000, learning_rate=0.05, num_leaves=63,
                       min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                       random_state=0, verbose=-1)
    m.fit(Xt, yt, group=gt, eval_set=[(Xv, yv)], eval_group=[gv], eval_at=[10],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def predict(m, groups, cols, key):
    for g in groups:
        g[key] = m.predict(np.column_stack([g[k] for k in cols]))


def main():
    d = pickle.load(open(ROOT / "data/processed.pkl", "rb"))
    s_tr = pickle.load(open(ROOT / "artifacts/dev_scores_transformer.pkl", "rb"))
    s_mp = pickle.load(open(ROOT / "artifacts/dev_scores_meanpool.pkl", "rb"))
    groups = build(d, d["dev"], s_tr, s_mp)
    halves = np.array([r["half"] for r in d["dev"]])
    train_g = [g for g, h in zip(groups, halves) if h == 0]
    test_g = [g for g, h in zip(groups, halves) if h == 1]

    full = fit_ranker(train_g, NEURAL + OTHER); predict(full, test_g, NEURAL + OTHER, "rerank_full")
    noneu = fit_ranker(train_g, OTHER); predict(noneu, test_g, OTHER, "rerank_no_neural")

    models = {"Popularity (train-period clicks)": "popularity", "Category affinity": "category",
              "Two-tower, mean-pool user tower": "s_mp", "Two-tower, transformer user tower": "s_tr",
              "LambdaRank, no neural features": "rerank_no_neural", "LambdaRank + two-tower features": "rerank_full"}
    res, per = {}, {}
    for name, k in models.items():
        res[name], per[name] = evaluate(test_g, k)

    best = "LambdaRank + two-tower features"
    boot = {f"{best} vs {o}": {m: paired_bootstrap(per[best][m], per[o][m]) for m in ["AUC", "nDCG@10"]}
            for o in ["Popularity (train-period clicks)", "Two-tower, transformer user tower", "LambdaRank, no neural features"]}

    # Cold start: rank only the candidates never shown in the train period.
    cold = []
    for g in test_g:
        msk = g["is_new"] == 1
        if msk.sum() >= 2:
            cold.append({"labels": g["labels"][msk], **{k: g[k][msk] for k in models.values()}})
    cold_res = {name: evaluate(cold, k)[0] for name, k in models.items()}
    test_clicks = sum(g["labels"].sum() for g in test_g)
    new_clicks = sum(g["labels"][g["is_new"] == 1].sum() for g in test_g)

    # Segments by history length.
    seg = {}
    for lab, lo, hi in [("no history", 0, 0), ("1-9 clicks", 1, 9), ("10+ clicks", 10, 10**9)]:
        sg = [g for g in test_g if lo <= g["hist_len"] <= hi]
        seg[lab] = {"impressions": len(sg), **{n: round(evaluate(sg, k)[0]["AUC"], 4) for n, k in models.items()
                                               if k in ("popularity", "s_tr", "rerank_full")}}

    # Retrieval over the full dev-day inventory (two-tower transformer vs popularity).
    inv = np.unique(np.concatenate([r["cands"] for r in d["dev"]]))
    nv = np.load(ROOT / "artifacts/news_vecs_transformer.npy")[inv]
    uv = np.load(ROOT / "artifacts/dev_user_vecs_transformer.npy")[halves == 1]
    test_rows = [r for r in d["dev"] if r["half"] == 1]
    pop_order = np.argsort(-d["train_clicks"][inv], kind="stable")
    Ks = [10, 50, 100]; hit_tt = {k: 0 for k in Ks}; hit_pop = {k: 0 for k in Ks}; total = 0
    for r, u in zip(test_rows, uv):
        clicked = set(r["cands"][r["labels"] == 1].tolist())
        if not clicked or len(r["hist"]) == 0:
            continue
        top = inv[np.argsort(-(nv @ u))[:max(Ks)]]
        for k in Ks:
            hit_tt[k] += len(clicked & set(top[:k].tolist())); hit_pop[k] += len(clicked & set(inv[pop_order[:k]].tolist()))
        total += len(clicked)
    retrieval = {"inventory_size": int(len(inv)), "clicks_evaluated": total,
                 **{f"Recall@{k}": {"two_tower_transformer": hit_tt[k] / total, "popularity": hit_pop[k] / total} for k in Ks}}

    imp = dict(zip(NEURAL + OTHER, full.booster_.feature_importance("gain").round(1).tolist()))
    out = {"test_half": {"impressions": len(test_g), "users": len({g['uid'] for g in test_g})},
           "results": res, "bootstrap_95ci": boot,
           "cold_start": {"share_of_test_clicks_on_new_articles": new_clicks / test_clicks,
                          "impressions": len(cold), "results": {k: v["AUC"] for k, v in cold_res.items()}},
           "by_history_length_AUC": seg, "retrieval_full_inventory": retrieval,
           "reranker": {"best_iteration": full.best_iteration_, "feature_gain": imp}}
    json.dump(out, open(ROOT / "results/evaluation.json", "w"), indent=2)
    full.booster_.save_model(str(ROOT / "artifacts/reranker.txt"))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
