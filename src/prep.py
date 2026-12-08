"""Parse MIND-small into compact arrays.

Outputs data/processed.pkl with:
  news index, tokenized titles, category ids, entity vectors,
  train behaviors (Nov 9-14) and dev behaviors (Nov 15) split into two disjoint user halves.
Vocabulary is built from train-period news only so dev text never shapes the model's vocabulary.
"""
import json, pickle, re, zlib
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = {"train": ROOT / "data/train/MINDsmall_train", "dev": ROOT / "data/dev/MINDsmall_dev"}
TITLE_LEN = 20
TOKEN = re.compile(r"[a-z0-9']+")


def tokenize(text):
    return TOKEN.findall(text.lower())


def user_half(uid):
    """Deterministic, stable split of dev users into two disjoint halves."""
    return zlib.crc32(uid.encode()) % 2


def load_news():
    news = {}
    for split in ["train", "dev"]:
        with open(RAW[split] / "news.tsv", encoding="utf-8") as f:
            for line in f:
                nid, cat, sub, title, abstract, url, tent, aent = line.rstrip("\n").split("\t")
                if nid in news:
                    continue
                ents = [e["WikidataId"] for e in json.loads(tent or "[]")] + [e["WikidataId"] for e in json.loads(aent or "[]")]
                news[nid] = {"cat": cat, "sub": sub, "title": title, "ents": ents, "in_train_file": split == "train"}
    return news


def load_entity_vecs():
    vecs = {}
    for split in ["train", "dev"]:
        with open(RAW[split] / "entity_embedding.vec") as f:
            for line in f:
                p = line.split()
                if p and p[0] not in vecs:
                    vecs[p[0]] = np.asarray(p[1:], dtype=np.float32)
    return vecs


def load_behaviors(split):
    rows = []
    with open(RAW[split] / "behaviors.tsv") as f:
        for line in f:
            iid, uid, t, hist, imp = line.rstrip("\n").split("\t")
            cands, labels = [], []
            for x in imp.split():
                n, y = x.rsplit("-", 1)
                cands.append(n); labels.append(int(y))
            rows.append({"iid": int(iid), "uid": uid, "time": t, "hist": hist.split() if hist else [],
                         "cands": cands, "labels": labels})
    return rows


def main():
    news = load_news()
    train_b = load_behaviors("train")
    dev_b = load_behaviors("dev")

    # Vocabulary: titles of news that appear in the train-period files only.
    counts = Counter()
    for n in news.values():
        if n["in_train_file"]:
            counts.update(tokenize(n["title"]))
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, c in counts.items():
        if c >= 2:
            vocab[w] = len(vocab)
    cats = {"<unk>": 0}; subs = {"<unk>": 0}
    for n in news.values():
        if n["in_train_file"]:
            cats.setdefault(n["cat"], len(cats)); subs.setdefault(n["sub"], len(subs))

    nids = ["<pad>"] + sorted(news)
    nindex = {n: i for i, n in enumerate(nids)}
    N = len(nids)
    titles = np.zeros((N, TITLE_LEN), dtype=np.int64)
    cat = np.zeros(N, dtype=np.int64); sub = np.zeros(N, dtype=np.int64)
    ent = np.zeros((N, 100), dtype=np.float32); has_ent = np.zeros(N, dtype=bool)
    evecs = load_entity_vecs()
    for n, i in nindex.items():
        if n == "<pad>":
            continue
        d = news[n]
        toks = [vocab.get(w, 1) for w in tokenize(d["title"])][:TITLE_LEN]
        titles[i, :len(toks)] = toks
        cat[i] = cats.get(d["cat"], 0); sub[i] = subs.get(d["sub"], 0)
        vs = [evecs[e] for e in d["ents"] if e in evecs]
        if vs:
            ent[i] = np.mean(vs, axis=0); has_ent[i] = True

    # Article statistics from the train period only (used by popularity baseline and reranker).
    clicks = np.zeros(N, dtype=np.float32); shows = np.zeros(N, dtype=np.float32)
    for b in train_b:
        for c, y in zip(b["cands"], b["labels"]):
            clicks[nindex[c]] += y; shows[nindex[c]] += 1
    seen_in_train = shows > 0

    def enc(rows):
        return [{"iid": r["iid"], "uid": r["uid"], "time": r["time"],
                 "hist": np.array([nindex[h] for h in r["hist"]], dtype=np.int64),
                 "cands": np.array([nindex[c] for c in r["cands"]], dtype=np.int64),
                 "labels": np.array(r["labels"], dtype=np.int8)} for r in rows]

    train_e = enc(train_b); dev_e = enc(dev_b)
    for r in dev_e:
        r["half"] = user_half(r["uid"])
    out = {"nids": nids, "titles": titles, "cat": cat, "sub": sub, "ent": ent, "has_ent": has_ent,
           "vocab_size": len(vocab), "n_cat": len(cats), "n_sub": len(subs),
           "train_clicks": clicks, "train_shows": shows, "seen_in_train": seen_in_train,
           "train": train_e, "dev": dev_e}
    with open(ROOT / "data/processed.pkl", "wb") as f:
        pickle.dump(out, f)
    stats = {"news_total": N - 1, "vocab": len(vocab), "categories": len(cats) - 1, "subcategories": len(subs) - 1,
             "train_impressions": len(train_e), "dev_impressions": len(dev_e),
             "train_clicks": int(sum(r["labels"].sum() for r in train_e)),
             "dev_half0_impressions": sum(r["half"] == 0 for r in dev_e),
             "dev_half1_impressions": sum(r["half"] == 1 for r in dev_e),
             "dev_users_half0": len({r["uid"] for r in dev_e if r["half"] == 0}),
             "dev_users_half1": len({r["uid"] for r in dev_e if r["half"] == 1}),
             "news_with_entity_vector": int(has_ent.sum())}
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(stats, open(ROOT / "results/data_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
