"""Text normalisation and a field-level BM25 scorer.

The analyzer mirrors the ElasticSearch index in es/index_mapping.json
(lowercase, ASCII folding, English possessive + light stemming), so offline
features line up with what the live index scores.
"""
import re
import unicodedata

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

TOKEN = re.compile(r"[a-z0-9]+")
STOP = {"for", "the", "a", "an", "and", "of", "with", "in", "to", "on", "by", "set"}


def light_stem(tok):
    # Same intent as ES "light_english": plural folding only.
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("es") and tok[-3] in "sxz":
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


# Shopper vocabulary -> catalog vocabulary. Mirrors the "intimates_synonyms"
# filter in es/index_mapping.json.
SYNONYMS = {"pj": "pajama", "pjs": "pajama", "pyjama": "pajama", "jammie": "pajama",
            "nightie": "nightgown", "undie": "underwear", "knicker": "panty",
            "bralet": "bralette", "pushup": "push", "teddie": "teddy",
            "boyshort": "boyshort", "cheekie": "cheeky", "lingery": "lingerie"}


def analyze(text):
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = text.lower().replace("'s", "")
    out = []
    for t in TOKEN.findall(text):
        if t in STOP:
            continue
        t = light_stem(t)
        out.append(SYNONYMS.get(t, t))
    return out


class BM25Field:
    """Okapi BM25 over one text field, vectorised with sparse matrices."""

    def __init__(self, docs, k1=1.2, b=0.75):
        self.vec = CountVectorizer(analyzer=analyze)
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float32)
        n = tf.shape[0]
        df = np.diff(tf.tocsc().indptr)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = dl.mean() if dl.mean() > 0 else 1.0
        # Pre-compute the saturated term weight for every non-zero (doc, term).
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        denom = tf.data + k1 * (1 - b + b * dl[rows] / avgdl)
        tf.data = (tf.data * (k1 + 1) / denom) * self.idf[tf.indices]
        self.w = tf

    def query_vector(self, query):
        q = self.vec.transform([query])
        q.data[:] = 1.0  # duplicate query terms count once, as in ES "or" match
        return q

    def score(self, query, doc_idx):
        """BM25 of one query against the given document rows."""
        q = self.query_vector(query)
        return np.asarray(self.w[doc_idx] @ q.T.toarray()).ravel()

    def score_all(self, query):
        q = self.query_vector(query)
        return np.asarray(self.w @ q.T.toarray()).ravel()


def coverage(query, text):
    """Share of distinct query terms found in the text."""
    q = set(analyze(query))
    if not q:
        return 0.0
    return len(q & set(analyze(text))) / len(q)
