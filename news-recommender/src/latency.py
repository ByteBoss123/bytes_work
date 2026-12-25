"""Replay real dev-day clicks from held-out (half 1) users through the API and record latency."""
import json, time
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from serve import create_app, load_default

ROOT = Path(__file__).resolve().parents[1]


def main(n_users=300):
    d, rec = load_default()
    client = TestClient(create_app(rec))
    rows = [r for r in d["dev"] if r["half"] == 1 and len(r["hist"]) and r["labels"].sum()][:n_users]
    upd, req, errors = [], [], 0
    for r in rows:
        uid = r["uid"] + "_replay"
        rec.hist[uid] = [int(h) for h in r["hist"][-HIST:]]  # warm the user's history (not timed)
        rec._recompute(uid)
        for c in r["cands"][r["labels"] == 1]:
            t = time.perf_counter(); a = client.post("/click", json={"user_id": uid, "news_id": d["nids"][c]}); upd.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); b = client.get(f"/recommend/{uid}?k=10"); req.append((time.perf_counter() - t) * 1000)
            errors += (a.status_code != 200) + (b.status_code != 200 or len(b.json()["items"]) != 10)
    q = lambda x, p: float(np.percentile(x, p))
    out = {"users": len(rows), "clicks_replayed": len(upd), "requests": len(upd) + len(req), "errors": int(errors),
           "pool_size": int(len(rec.pool)),
           "click_update_ms": {"p50": q(upd, 50), "p95": q(upd, 95)},
           "recommend_ms": {"p50": q(req, 50), "p95": q(req, 95)},
           "note": "In-process FastAPI TestClient on a 2-vCPU CPU machine; no network hop."}
    json.dump(out, open(ROOT / "results/latency.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


HIST = 50
if __name__ == "__main__":
    main()
