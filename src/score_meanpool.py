"""Mean-pool user-tower baseline: average of the user's clicked-article vectors from the trained news tower.

It shares the transformer model's news encoder, so the comparison isolates the user tower:
mean of history vectors vs. transformer encoder + attention pooling.
"""
import pickle
from pathlib import Path
import numpy as np
from train_twotower import pad_hist

ROOT = Path(__file__).resolve().parents[1]


def main():
    d = pickle.load(open(ROOT / "data/processed.pkl", "rb"))
    nv = np.load(ROOT / "artifacts/news_vecs_transformer.npy")
    users, scores = [], []
    for r in d["dev"]:
        h = pad_hist(r["hist"]); h = h[h != 0]
        u = nv[h].mean(0) if len(h) else np.zeros(nv.shape[1], np.float32)
        users.append(u); scores.append(nv[r["cands"]] @ u)
    np.save(ROOT / "artifacts/dev_user_vecs_meanpool.npy", np.stack(users))
    pickle.dump(scores, open(ROOT / "artifacts/dev_scores_meanpool.pkl", "wb"))
    print("scored", len(scores))


if __name__ == "__main__":
    main()
