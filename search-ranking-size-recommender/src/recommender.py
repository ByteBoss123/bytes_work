"""Size-aware recommendations on real Rent the Runway rentals.

Time split: everything before 2017-07-01 is history; rentals from 2017-07-01
to 2018-01-08 are the test window. Blend weights and the fit-risk penalty are
chosen on a validation window (2017-04-01 to 2017-06-30) using only earlier
history, then frozen and applied once to the test window.

Candidates scored for every user:
  pop      - item rentals in the trailing 180 days (recency-weighted)
  profile  - rentals by the 200 nearest customers by body profile (height,
             weight, band, cup, body type, age) who reported "fit"; works for
             first-time customers who only filled in a size profile
  itemknn  - co-rental similarity to the customer's own past rentals
Final score = blend * (1 - item misfit rate) ** alpha.
"""
import json

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import NearestNeighbors

from config import DATA, OUT
from fit_model import BODY_TYPES, CUP_ORDER

K = 10
SEED = 7
PROFILE_COLS = ["height_in", "weight_lbs", "band", "cup_ord", "age"]


def profiles(d):
    p = d[["user_id", "height_in", "weight_lbs", "band", "age", "body_type", "review_date"]].copy()
    p["cup_ord"] = d["cup"].map(CUP_ORDER)
    # Latest self-reported profile per customer.
    return p.sort_values("review_date").groupby("user_id").last()


def profile_matrix(p, stats):
    z = (p[PROFILE_COLS] - stats["mean"]) / stats["std"]
    z = z.fillna(0.0)  # missing measurement = population average
    bt = pd.get_dummies(pd.Categorical(p["body_type"], categories=BODY_TYPES)).to_numpy(float)
    return np.hstack([z.to_numpy(), 0.75 * bt])


def minmax_rows(m):
    m = m.astype(np.float64)
    lo, hi = m.min(axis=1, keepdims=True), m.max(axis=1, keepdims=True)
    return np.where(hi > lo, (m - lo) / np.where(hi > lo, hi - lo, 1), 0.0)


class Recommender:
    def __init__(self, hist, cutoff, n_neighbors=200, pop_days=180, shrink=20):
        self.cutoff = cutoff
        self.items = np.array(sorted(hist["item_id"].unique()))
        self.item_pos = pd.Series(np.arange(len(self.items)), index=self.items)
        age_days = (cutoff - hist["review_date"]).dt.days
        recent = hist[age_days <= pop_days]
        w = np.exp(-(cutoff - recent["review_date"]).dt.days / 90.0)
        self.pop = np.bincount(self.item_pos[recent["item_id"]].to_numpy(), weights=w,
                               minlength=len(self.items))

        # Item fit risk from history, shrunk toward the global misfit rate.
        mis = (hist["fit"] != "fit").astype(float)
        g = mis.groupby(hist["item_id"])
        glob = mis.mean()
        self.misfit = ((g.sum() + glob * shrink) / (g.size() + shrink)).reindex(self.items).to_numpy()
        self.misfit_of = pd.Series(self.misfit, index=self.items)

        # Customer x item matrices.
        self.users = np.array(sorted(hist["user_id"].unique()))
        self.user_pos = pd.Series(np.arange(len(self.users)), index=self.users)
        ui = sparse.csr_matrix((np.ones(len(hist)), (self.user_pos[hist["user_id"]].to_numpy(),
                                                     self.item_pos[hist["item_id"]].to_numpy())),
                               shape=(len(self.users), len(self.items)))
        ui.data[:] = 1.0
        self.ui = ui
        fit_rows = hist[hist["fit"] == "fit"]
        self.ui_fit = sparse.csr_matrix(
            (np.ones(len(fit_rows)), (self.user_pos[fit_rows["user_id"]].to_numpy(),
                                      self.item_pos[fit_rows["item_id"]].to_numpy())),
            shape=ui.shape)
        # Item-item cosine on co-rentals.
        norms = np.sqrt(np.asarray(ui.sum(axis=0)).ravel()) + 1e-9
        co = (ui.T @ ui).tocsr().astype(np.float64)
        co.setdiag(0)
        co = sparse.diags(1 / norms) @ co @ sparse.diags(1 / norms)
        self.item_sim = co.tocsr()

        prof = profiles(hist)
        self.prof_stats = {"mean": prof[PROFILE_COLS].mean(), "std": prof[PROFILE_COLS].std()}
        self.prof_users = self.user_pos[prof.index].to_numpy()
        self.nn = NearestNeighbors(n_neighbors=n_neighbors).fit(profile_matrix(prof, self.prof_stats))

    def component_scores(self, user_ids, user_profiles):
        n = len(user_ids)
        pop = np.tile(self.pop, (n, 1))
        # Profile neighbours (first-time customers only need the size quiz).
        _, nb = self.nn.kneighbors(profile_matrix(user_profiles.loc[user_ids], self.prof_stats))
        rows = np.repeat(np.arange(n), nb.shape[1])
        A = sparse.csr_matrix((np.ones(rows.size), (rows, self.prof_users[nb.ravel()])),
                              shape=(n, len(self.users)))
        prof = (A @ self.ui_fit).toarray()
        # Item-kNN from the customer's own history (zero for new customers).
        known = pd.Index(user_ids).isin(self.users)
        hist_rows = sparse.csr_matrix((n, len(self.items)))
        if known.any():
            idx = self.user_pos[np.asarray(user_ids)[known]].to_numpy()
            H = sparse.lil_matrix((n, len(self.items)))
            H[np.where(known)[0]] = self.ui[idx]
            hist_rows = H.tocsr()
        iknn = (hist_rows @ self.item_sim).toarray()
        return {"pop": minmax_rows(pop), "profile": minmax_rows(prof),
                "itemknn": minmax_rows(iknn)}, hist_rows

    def rank(self, comps, hist_rows, weights, alpha, k=K):
        s = sum(weights[c] * comps[c] for c in weights)
        s = s * (1 - self.misfit)[None, :] ** alpha
        s[hist_rows.nonzero()] = -np.inf  # do not re-recommend past rentals
        top = np.argpartition(-s, k, axis=1)[:, :k]
        order = np.take_along_axis(top, np.argsort(-np.take_along_axis(s, top, 1), axis=1), 1)
        return self.items[order]


def evaluate(recs, user_ids, truth, fit_truth, misfit_of=None, k=K):
    disc = 1 / np.log2(np.arange(2, k + 2))
    rows = []
    for u, r in zip(user_ids, recs):
        rel = truth[u]
        hits = np.isin(r, list(rel))
        idcg = disc[:min(len(rel), k)].sum()
        fit_hits = sum(1 for it in r if it in fit_truth.get(u, set()))
        row = {"user_id": u, "hit": float(hits.any()), "ndcg": (hits * disc).sum() / idcg,
               "recall": hits.sum() / len(rel), "fit_hit": float(fit_hits > 0)}
        if misfit_of is not None:
            row["exp_misfit"] = float(misfit_of[r].mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("user_id")


def window(d, start, end, catalog):
    w = d[(d.review_date >= start) & (d.review_date < end) & d.item_id.isin(catalog)]
    truth = w.groupby("user_id")["item_id"].apply(set).to_dict()
    fit_truth = w[w.fit == "fit"].groupby("user_id")["item_id"].apply(set).to_dict()
    return w, truth, fit_truth


def score_policies(rec, d, start, end, policies, sample=None, seed=SEED):
    w, truth, fit_truth = window(d, start, end, set(rec.items))
    users = np.array(sorted(truth))
    if sample and len(users) > sample:
        users = np.sort(np.random.default_rng(seed).choice(users, sample, replace=False))
    # Profile = what the customer had entered by the window (their earliest rental in it).
    prof = profiles(pd.concat([d[d.review_date < start], w.sort_values("review_date").groupby("user_id").head(1)]))
    out = {}
    for b in range(0, len(users), 2000):
        batch = users[b:b + 2000]
        comps, hist_rows = rec.component_scores(batch, prof)
        for name, (wts, alpha) in policies.items():
            out.setdefault(name, []).append(evaluate(rec.rank(comps, hist_rows, wts, alpha),
                                                     batch, truth, fit_truth, rec.misfit_of))
    res = {k: pd.concat(v) for k, v in out.items()}
    warm = pd.Index(users).isin(rec.users)
    return res, warm, w


def bootstrap(a, b, n=5000, seed=SEED):
    d = (a - b).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    boots = d[idx].mean(axis=1)
    return {"delta": float(d.mean()), "ci95": [float(np.percentile(boots, 2.5)),
                                               float(np.percentile(boots, 97.5))]}


def main():
    d = pd.read_parquet(DATA / "rtr_orders.parquet")
    val_start, test_start, test_end = (pd.Timestamp("2017-04-01"), pd.Timestamp("2017-07-01"),
                                       pd.Timestamp("2018-02-01"))

    # ---- validation: tune blend + fit penalty ----
    rec_v = Recommender(d[d.review_date < val_start], val_start)
    grid = {}
    for w_prof in [0.0, 0.5, 1.0, 2.0]:
        for w_ik in [0.0, 0.5, 1.0, 2.0]:
            for alpha in [0.0, 1.0, 2.0, 4.0]:
                grid[f"p{w_prof}_i{w_ik}_a{alpha}"] = ({"pop": 1.0, "profile": w_prof, "itemknn": w_ik}, alpha)
    val_res, val_warm, _ = score_policies(rec_v, d, val_start, test_start, grid, sample=8000)

    def table(mask):
        return pd.DataFrame({k: v[mask].mean() for k, v in val_res.items()}).T

    chosen, val_tables = {}, {}
    for seg, mask in [("returning", val_warm), ("first_time", ~val_warm)]:
        t = table(mask).sort_values("ndcg", ascending=False)
        val_tables[seg] = t
        t.round(5).rename_axis("policy").to_csv(OUT / f"recs_validation_grid_{seg}.csv")
        best = t.index[0]
        # Fit guardrail, decided on validation before test was scored: keep the
        # accuracy-best blend and pick the fit penalty that maximises hits the
        # renter reported as true-to-size ("fit_hit"). (A first rule, "largest
        # penalty within 2% NDCG", was tried on validation and picked no penalty;
        # it was replaced by this business objective. Disclosed in README.)
        stem = best.rsplit("_a", 1)[0]
        same = t[t.index.str.startswith(stem + "_a")]
        guard = same["fit_hit"].idxmax()
        chosen[seg] = {"accuracy": best, "fit_guardrail": guard}

    # ---- test: frozen policies, scored once ----
    rec = Recommender(d[d.review_date < test_start], test_start)
    pol = {"popularity": ({"pop": 1.0, "profile": 0.0, "itemknn": 0.0}, 0.0)}
    for seg in chosen:
        for kind, name in chosen[seg].items():
            pol[f"{seg}__{kind}"] = grid[name]
    raw, warm, w = score_policies(rec, d, test_start, test_end, pol)
    seg_mask = {"returning": warm, "first_time": ~warm}
    # Assemble segment-routed policies: each user gets their segment's choice.
    res = {"popularity": raw["popularity"]}
    for kind in ["accuracy", "fit_guardrail"]:
        parts = [raw[f"{seg}__{kind}"][seg_mask[seg]] for seg in seg_mask]
        res[f"segment_routed_{kind}"] = pd.concat(parts).loc[raw["popularity"].index]
    summ = {}
    for name, r in res.items():
        summ[name] = {seg: r[mask].mean().round(4).to_dict() for seg, mask in
                      [("all", np.ones(len(r), bool)), ("returning", warm), ("first_time", ~warm)]}
    acc, gr, popr = res["segment_routed_accuracy"], res["segment_routed_fit_guardrail"], res["popularity"]
    metrics = {
        "split": {"validation": [str(val_start.date()), str(test_start.date())],
                  "test": [str(test_start.date()), "2018-01-08"]},
        "test_users": int(len(warm)), "returning_users": int(warm.sum()),
        "first_time_users": int((~warm).sum()),
        "test_rentals_on_known_items": int(len(w)),
        "catalog_items": int(len(rec.items)),
        "chosen_on_validation": chosen,
        "validation_top3": {seg: t.head(3).round(4).to_dict(orient="index") for seg, t in val_tables.items()},
        "test": summ,
        "accuracy_vs_popularity_ndcg": bootstrap(acc["ndcg"], popr["ndcg"]),
        "accuracy_vs_popularity_hit": bootstrap(acc["hit"], popr["hit"]),
        "first_time_accuracy_vs_popularity_ndcg": bootstrap(acc["ndcg"][~warm], popr["ndcg"][~warm]),
        "returning_accuracy_vs_popularity_ndcg": bootstrap(acc["ndcg"][warm], popr["ndcg"][warm]),
        "guardrail_vs_accuracy_exp_misfit": bootstrap(gr["exp_misfit"], acc["exp_misfit"]),
        "guardrail_vs_accuracy_ndcg": bootstrap(gr["ndcg"], acc["ndcg"]),
        "guardrail_vs_accuracy_fit_hit": bootstrap(gr["fit_hit"], acc["fit_hit"]),
    }
    (OUT / "recs_metrics.json").write_text(json.dumps(metrics, indent=2))
    per_user = pd.concat({k: v for k, v in res.items()}, axis=1)
    per_user.columns = [f"{a}_{b}" for a, b in per_user.columns]
    per_user["segment"] = np.where(warm, "returning", "first_time")
    per_user.reset_index().to_csv(OUT / "recs_per_user.csv", index=False)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ["validation_top3"]}, indent=1))


if __name__ == "__main__":
    main()
