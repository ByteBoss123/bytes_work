"""Two-tower news recommender: NRMS-style news encoder + two user-tower variants."""
import torch
import torch.nn as nn
import torch.nn.functional as F

HIST_LEN = 50
DIM = 128


class AdditiveAttention(nn.Module):
    def __init__(self, dim, hidden=128):
        super().__init__()
        self.proj = nn.Linear(dim, hidden)
        self.q = nn.Linear(hidden, 1, bias=False)

    def forward(self, x, mask=None):  # x: B,L,D ; mask: B,L (True = keep)
        a = self.q(torch.tanh(self.proj(x))).squeeze(-1)
        if mask is not None:
            a = a.masked_fill(~mask, -1e4)
        w = torch.softmax(a, dim=-1)
        return torch.bmm(w.unsqueeze(1), x).squeeze(1)


class NewsEncoder(nn.Module):
    """Title words (self-attention + attention pooling), category, subcategory and Wikidata entity vectors."""

    def __init__(self, vocab_size, n_cat, n_sub, dim=DIM, dropout=0.2):
        super().__init__()
        self.word = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.mha = nn.MultiheadAttention(dim, 4, dropout=dropout, batch_first=True)
        self.pool = AdditiveAttention(dim)
        self.cat = nn.Embedding(n_cat, 32)
        self.sub = nn.Embedding(n_sub, 32)
        self.ent = nn.Linear(100, 64)
        self.out = nn.Linear(dim + 32 + 32 + 64, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, title, cat, sub, ent, has_ent):
        mask = title != 0
        mask[:, 0] = True  # avoid all-masked rows for empty titles
        x = self.drop(self.word(title))
        x, _ = self.mha(x, x, x, key_padding_mask=~mask)
        t = self.pool(self.drop(x), mask)
        e = self.ent(ent) * has_ent.unsqueeze(-1).float()
        return self.out(torch.cat([t, self.cat(cat), self.sub(sub), e], dim=-1))


class MeanPoolUser(nn.Module):
    def forward(self, hvec, hmask):
        m = hmask.unsqueeze(-1).float()
        return (hvec * m).sum(1) / m.sum(1).clamp(min=1.0)


class TransformerUser(nn.Module):
    """Transformer encoder over the last HIST_LEN clicks with recency position embeddings, then attention pooling."""

    def __init__(self, dim=DIM, dropout=0.2):
        super().__init__()
        self.pos = nn.Embedding(HIST_LEN, dim)
        layer = nn.TransformerEncoderLayer(dim, 4, 256, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.pool = AdditiveAttention(dim)

    def forward(self, hvec, hmask):
        B, L, _ = hvec.shape
        # position 0 = most recent click (histories are right-aligned: newest last)
        pos = torch.arange(L - 1, -1, -1, device=hvec.device).unsqueeze(0).expand(B, L)
        safe = hmask.clone(); safe[:, -1] = True
        x = self.enc(hvec + self.pos(pos), src_key_padding_mask=~safe)
        return self.pool(x, safe)


class TwoTower(nn.Module):
    def __init__(self, vocab_size, n_cat, n_sub, user_tower="transformer"):
        super().__init__()
        self.news = NewsEncoder(vocab_size, n_cat, n_sub)
        self.user = TransformerUser() if user_tower == "transformer" else MeanPoolUser()

    def encode_news(self, feats, ids):
        return self.news(feats["titles"][ids], feats["cat"][ids], feats["sub"][ids], feats["ent"][ids], feats["has_ent"][ids])

    def forward(self, feats, hist, cands):
        """hist: B,L news ids (0 = pad); cands: B,C. Returns B,C scores. Encodes each unique article once."""
        uniq, inv = torch.unique(torch.cat([hist.flatten(), cands.flatten()]), return_inverse=True)
        vecs = self.encode_news(feats, uniq)
        hv = vecs[inv[: hist.numel()]].view(*hist.shape, -1)
        cv = vecs[inv[hist.numel():]].view(*cands.shape, -1)
        u = self.user(hv, hist != 0)
        return torch.einsum("bd,bcd->bc", u, cv)
