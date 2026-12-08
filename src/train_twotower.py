"""Train a two-tower model on Nov 9-14 clicks; select the epoch on dev half 0; score every dev impression.

Usage: python src/train_twotower.py {transformer|meanpool} [epochs]
"""
import json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import TwoTower, HIST_LEN
from metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
NEG = 4
BATCH = 128
torch.manual_seed(42); np.random.seed(42)
torch.set_num_threads(2)


def feats_tensors(d):
    return {"titles": torch.from_numpy(d["titles"]), "cat": torch.from_numpy(d["cat"]), "sub": torch.from_numpy(d["sub"]),
            "ent": torch.from_numpy(d["ent"]), "has_ent": torch.from_numpy(d["has_ent"])}


def pad_hist(h):
    h = h[-HIST_LEN:]
    out = np.zeros(HIST_LEN, dtype=np.int64)
    if len(h):
        out[-len(h):] = h  # right-aligned, newest last
    return out


def build_samples(rows, rng):
    """One sample per click: (history, [pos, 4 negatives from the same impression])."""
    H, C = [], []
    for r in rows:
        if len(r["hist"]) == 0:
            continue
        pos = r["cands"][r["labels"] == 1]; neg = r["cands"][r["labels"] == 0]
        if len(neg) == 0:
            continue
        hp = pad_hist(r["hist"])
        for p in pos:
            ns = rng.choice(neg, NEG, replace=len(neg) < NEG)
            H.append(hp); C.append(np.concatenate([[p], ns]))
    return np.stack(H), np.stack(C)


@torch.no_grad()
def encode_all_news(model, feats, n, bs=4096):
    model.eval()
    out = []
    for i in range(0, n, bs):
        out.append(model.encode_news(feats, torch.arange(i, min(i + bs, n))))
    v = torch.cat(out); v[0] = 0
    return v


@torch.no_grad()
def score_rows(model, news_vecs, rows, bs=1024):
    model.eval()
    users, scores = [], []
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        hist = torch.from_numpy(np.stack([pad_hist(r["hist"]) for r in chunk]))
        u = model.user(news_vecs[hist], hist != 0)
        users.append(u)
        for j, r in enumerate(chunk):
            scores.append((news_vecs[torch.from_numpy(r["cands"])] @ u[j]).numpy())
    return torch.cat(users).numpy(), scores


def main():
    variant = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    d = pickle.load(open(ROOT / "data/processed.pkl", "rb"))
    feats = feats_tensors(d)
    rng = np.random.default_rng(0)
    H, C = build_samples(d["train"], rng)
    print(f"{variant}: {len(H):,} training samples", flush=True)
    val_rows = [r for r in d["dev"] if r["half"] == 0][:6000]
    model = TwoTower(d["vocab_size"], d["n_cat"], d["n_sub"], variant)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    log, best = [], (-1, None, 0)
    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(H)); t0 = time.time(); tot = 0.0
        for k, i in enumerate(range(0, len(H), BATCH)):
            b = perm[i:i + BATCH]
            logits = model(feats, torch.from_numpy(H[b]), torch.from_numpy(C[b]))
            loss = F.cross_entropy(logits, torch.zeros(len(b), dtype=torch.long))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
            if k % 300 == 0:
                print(f"  ep{ep} step {k} loss {tot / (k + 1):.4f} {time.time() - t0:.0f}s", flush=True)
        nv = encode_all_news(model, feats, len(d["nids"]))
        _, sc = score_rows(model, nv, val_rows)
        m, _ = evaluate([{"labels": r["labels"], "s": s} for r, s in zip(val_rows, sc)], "s")
        log.append({"epoch": ep, "train_loss": tot / (k + 1), "val_AUC": m["AUC"], "val_nDCG@10": m["nDCG@10"], "sec": time.time() - t0})
        print(log[-1], flush=True)
        if m["AUC"] > best[0]:
            best = (m["AUC"], {kk: v.clone() for kk, v in model.state_dict().items()}, ep)
    model.load_state_dict(best[1])
    (ROOT / "artifacts").mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / f"artifacts/twotower_{variant}.pt")
    nv = encode_all_news(model, feats, len(d["nids"]))
    users, scores = score_rows(model, nv, d["dev"])
    np.save(ROOT / f"artifacts/news_vecs_{variant}.npy", nv.numpy())
    np.save(ROOT / f"artifacts/dev_user_vecs_{variant}.npy", users)
    pickle.dump(scores, open(ROOT / f"artifacts/dev_scores_{variant}.pkl", "wb"))
    json.dump({"variant": variant, "best_epoch": best[2], "epochs": log}, open(ROOT / f"results/train_{variant}.json", "w"), indent=2)
    print("best epoch", best[2])


if __name__ == "__main__":
    main()
