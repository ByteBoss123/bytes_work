import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import impression_metrics, ndcg_at_k, mrr, paired_bootstrap  # noqa: E402
from model import TwoTower, TransformerUser, HIST_LEN  # noqa: E402
from prep import user_half, tokenize  # noqa: E402
from rerank import pct_rank  # noqa: E402
from serve import Recommender, create_app  # noqa: E402


def test_perfect_ranking_metrics():
    m = impression_metrics([0, 1, 0, 0], [0.1, 0.9, 0.2, 0.3])
    assert m["AUC"] == 1.0 and m["MRR"] == 1.0 and abs(m["nDCG@10"] - 1.0) < 1e-9


def test_single_class_impression_skipped():
    assert impression_metrics([0, 0, 0], [0.3, 0.2, 0.1]) is None


def test_mrr_and_ndcg_known_values():
    assert abs(mrr([0, 1], [0.9, 0.1]) - 0.5) < 1e-9
    assert abs(ndcg_at_k([0, 1], [0.9, 0.1], 10) - 1 / np.log2(3)) < 1e-9


def test_user_split_is_deterministic_and_disjoint():
    ids = [f"U{i}" for i in range(1000)]
    a = {u for u in ids if user_half(u) == 0}; b = {u for u in ids if user_half(u) == 1}
    assert a.isdisjoint(b) and len(a) + len(b) == 1000 and 400 < len(a) < 600
    assert all(user_half(u) == user_half(u) for u in ids[:10])


def test_pct_rank_ignores_list_length():
    assert pct_rank(np.array([3.0, 1.0, 2.0])).tolist() == [0.0, 1.0, 0.5]
    assert pct_rank(np.array([5.0, 4.0, 3.0, 2.0, 1.0]))[0] == 0.0


def test_bootstrap_ci_contains_true_difference():
    rng = np.random.default_rng(1)
    a = rng.normal(0.7, 0.1, 2000); b = a - 0.05 + rng.normal(0, 0.02, 2000)
    r = paired_bootstrap(a, b, n_boot=500)
    assert r["ci95"][0] <= 0.05 <= r["ci95"][1]


def _feats(n=30):
    g = torch.Generator().manual_seed(0)
    return {"titles": torch.randint(1, 50, (n, 20), generator=g), "cat": torch.randint(0, 3, (n,)),
            "sub": torch.randint(0, 5, (n,)), "ent": torch.randn(n, 100), "has_ent": torch.ones(n, dtype=torch.bool)}


def test_two_tower_shapes_and_padding():
    for variant in ["transformer", "meanpool"]:
        m = TwoTower(50, 3, 5, variant).eval()
        hist = torch.zeros(4, HIST_LEN, dtype=torch.long); hist[:, -3:] = torch.tensor([1, 2, 3])
        out = m(_feats(), hist, torch.randint(1, 30, (4, 5)))
        assert out.shape == (4, 5) and torch.isfinite(out).all()


def test_transformer_user_ignores_padding_values():
    u = TransformerUser().eval()
    v = torch.randn(1, HIST_LEN, 128); mask = torch.zeros(1, HIST_LEN, dtype=torch.bool); mask[0, -5:] = True
    v2 = v.clone(); v2[0, :-5] = 99.0
    assert torch.allclose(u(v, mask), u(v2, mask), atol=1e-5)


def test_api_click_changes_recommendations():
    from fastapi.testclient import TestClient
    nids = ["<pad>"] + [f"N{i}" for i in range(20)]
    vecs = np.random.default_rng(0).normal(size=(21, 128)).astype(np.float32); vecs[0] = 0
    rec = Recommender(nids, vecs, TransformerUser().state_dict(), nids[1:])
    c = TestClient(create_app(rec))
    assert c.post("/click", json={"user_id": "u", "news_id": "N1"}).status_code == 200
    first = c.get("/recommend/u?k=5").json()["items"]
    c.post("/click", json={"user_id": "u", "news_id": first[0]["news_id"]})
    second = c.get("/recommend/u?k=5").json()["items"]
    assert len(first) == 5 and first[0]["news_id"] not in {x["news_id"] for x in second}
    assert c.post("/click", json={"user_id": "u", "news_id": "N999"}).status_code == 404


def test_tokenize():
    assert tokenize("Trump's Wall: 2019 Update!") == ["trump's", "wall", "2019", "update"]
