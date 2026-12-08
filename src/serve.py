"""Real-time recommendation API (FastAPI).

Article vectors are precomputed by the trained news tower. A click updates the user's history and
the transformer user tower recomputes the user vector immediately, so the next request reflects it.
"""
import time
from pathlib import Path
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model import TransformerUser, HIST_LEN

ROOT = Path(__file__).resolve().parents[1]


class Click(BaseModel):
    user_id: str
    news_id: str


class Recommender:
    def __init__(self, nids, news_vecs, user_tower_state, pool_ids):
        self.nids = nids
        self.index = {n: i for i, n in enumerate(nids)}
        self.vecs = torch.from_numpy(news_vecs)
        self.user = TransformerUser()
        self.user.load_state_dict(user_tower_state)
        self.user.eval()
        self.pool = torch.tensor([self.index[n] for n in pool_ids])
        self.hist, self.uvec = {}, {}

    @torch.no_grad()
    def _recompute(self, uid):
        h = self.hist[uid][-HIST_LEN:]
        x = torch.zeros(1, HIST_LEN, dtype=torch.long)
        x[0, -len(h):] = torch.tensor(h)
        self.uvec[uid] = self.user(self.vecs[x], x != 0)[0]

    def click(self, uid, nid):
        if nid not in self.index:
            raise KeyError(nid)
        self.hist.setdefault(uid, []).append(self.index[nid])
        self._recompute(uid)

    @torch.no_grad()
    def recommend(self, uid, k=10):
        if uid not in self.uvec:
            return []
        s = self.vecs[self.pool] @ self.uvec[uid]
        seen = set(self.hist[uid])
        out = []
        for i in torch.argsort(s, descending=True).tolist():
            n = int(self.pool[i])
            if n not in seen:
                out.append({"news_id": self.nids[n], "score": float(s[i])})
            if len(out) == k:
                break
        return out


def create_app(rec: Recommender):
    app = FastAPI(title="MIND news recommender")

    @app.post("/click")
    def click(c: Click):
        t = time.perf_counter()
        try:
            rec.click(c.user_id, c.news_id)
        except KeyError:
            raise HTTPException(404, "unknown news_id")
        return {"ok": True, "update_ms": (time.perf_counter() - t) * 1000}

    @app.get("/recommend/{user_id}")
    def recommend(user_id: str, k: int = 10):
        return {"user_id": user_id, "items": rec.recommend(user_id, k)}

    return app


def load_default():
    import pickle
    d = pickle.load(open(ROOT / "data/processed.pkl", "rb"))
    state = torch.load(ROOT / "artifacts/twotower_transformer.pt")
    ustate = {k[len("user."):]: v for k, v in state.items() if k.startswith("user.")}
    pool = sorted({d["nids"][i] for r in d["dev"] for i in r["cands"]})
    return d, Recommender(d["nids"], np.load(ROOT / "artifacts/news_vecs_transformer.npy"), ustate, pool)
