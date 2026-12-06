import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from text import BM25Field, analyze, coverage  # noqa: E402
from search_ranking import ndcg_at_k  # noqa: E402
import fit_model as fm  # noqa: E402
import segment_events as se  # noqa: E402
import jsonschema  # noqa: E402


def test_analyzer_folds_plurals_and_synonyms():
    assert analyze("Women's PJs Bralettes") == ["women", "pajama", "bralette"]
    assert analyze("panties") == ["panty"]
    assert "for" not in analyze("bra for women")


def test_bm25_prefers_matching_doc_and_rewards_rare_terms():
    docs = ["red lace bralette", "cotton boxer briefs", "lace thong", "cotton pajama set"]
    bm = BM25Field(docs)
    s = bm.score_all("lace bralette")
    assert s.argmax() == 0
    assert s[1] == 0 and s[3] == 0
    # "bralette" (1 doc) is rarer than "lace" (2 docs) -> higher idf
    voc = bm.vec.vocabulary_
    assert bm.idf[voc["bralette"]] > bm.idf[voc["lace"]]


def test_coverage():
    assert coverage("black lace bra", "Lace Bra in Black") == 1.0
    assert coverage("black lace bra", "cotton bra") == pytest.approx(1 / 3)


def test_ndcg_perfect_and_worst():
    assert ndcg_at_k([3, 2, 0]) == pytest.approx(1.0)
    assert ndcg_at_k([0, 2, 3]) < 1.0
    assert np.isnan(ndcg_at_k([0, 0, 0]))


def _orders():
    return pd.DataFrame({
        "item_id": ["a", "a", "a", "b"], "fit": ["small", "fit", "fit", "large"],
        "size": [4, 8, 8, 12], "weight_lbs": [120, 130, 140, 150], "height_in": [64, 65, 66, 67],
        "band": [32, 34, 34, 36], "cup": ["b", "c", "c", "d"], "category": ["dress"] * 4})


def test_leave_one_out_item_stats_exclude_own_label():
    o = _orders()
    loo = fm.loo_item_stats(o, k=0)
    # Row 0 is the only "small" for item a; without it item a has 0 small.
    assert loo.loc[0, "item_small_share"] == 0.0
    # Rows 1 and 2 see the other "small" out of 2 remaining orders.
    assert loo.loc[1, "item_small_share"] == pytest.approx(0.5)
    # Item b has a single order -> no history left.
    assert np.isnan(loo.loc[3, "item_n"])


def test_segment_plan_rejects_bad_order():
    good = {"type": "track", "event": "Order Completed", "userId": "1", "timestamp": "2017-01-01T00:00:00Z",
            "properties": {"order_id": "x", "products": [{"product_id": "p", "category": "dress",
                                                          "size": 8.0, "fit_feedback": "fit"}]}}
    jsonschema.validate(good, se.PLAN["Order Completed"])
    bad = {**good, "properties": {"order_id": "x", "products": [{"product_id": "p", "category": "dress",
                                                                  "size": 8.0, "fit_feedback": "tight"}]}}
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, se.PLAN["Order Completed"])


def test_recommender_never_repeats_past_rentals():
    from recommender import Recommender
    rng = np.random.default_rng(0)
    n = 400
    d = pd.DataFrame({
        "user_id": rng.integers(0, 60, n).astype(str), "item_id": rng.integers(0, 40, n).astype(str),
        "review_date": pd.Timestamp("2017-01-01") + pd.to_timedelta(rng.integers(0, 150, n), "D"),
        "fit": rng.choice(["fit", "small", "large"], n), "size": rng.integers(0, 20, n),
        "height_in": rng.normal(65, 3, n), "weight_lbs": rng.normal(140, 15, n),
        "band": rng.choice([32, 34, 36], n), "cup": rng.choice(["b", "c", "d"], n),
        "body_type": rng.choice(["hourglass", "athletic"], n), "age": rng.integers(20, 50, n)})
    cutoff = pd.Timestamp("2017-06-01")
    rec = Recommender(d, cutoff, n_neighbors=10)
    from recommender import profiles
    users = np.array(sorted(d.user_id.unique()))[:20]
    comps, hist = rec.component_scores(users, profiles(d))
    recs = rec.rank(comps, hist, {"pop": 1, "profile": 1, "itemknn": 1}, alpha=1.0, k=5)
    for u, r in zip(users, recs):
        assert not set(r) & set(d.loc[d.user_id == u, "item_id"])
