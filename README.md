# News Personalization and Recommendation System (MIND)

A two-stage news recommender trained on **MIND-small**, Microsoft's public dataset of real MSN News click logs:

1. **Retrieval:** a PyTorch two-tower model. An NRMS-style news tower encodes article titles, categories and Wikidata entities. A transformer user tower encodes the reader's last 50 clicks.
2. **Ranking:** a LightGBM LambdaRank reranker that combines the two-tower scores with popularity, category-affinity and entity-similarity features.
3. **Serving:** a FastAPI service. Each click updates the reader's vector right away, so the next recommendation reflects it.

On held-out readers, the reranker reaches **0.708 AUC and 0.452 nDCG@10**, against 0.521 and 0.308 for a popularity baseline.

## Results

All results are on **test half 1: 36,601 impressions from 24,954 readers**. No model was fit on these readers. Metrics follow the official MIND definitions: per-impression AUC, MRR and nDCG@k, averaged over impressions.

| Model | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---|---|---|---|
| Popularity (train-period clicks) | 0.521 | 0.236 | 0.245 | 0.308 |
| Category affinity | 0.618 | 0.297 | 0.324 | 0.383 |
| Two-tower, mean-pool user tower | 0.630 | 0.305 | 0.334 | 0.393 |
| Two-tower, transformer user tower | 0.653 | 0.315 | 0.346 | 0.407 |
| LambdaRank, no neural features | 0.676 | 0.336 | 0.372 | 0.431 |
| **LambdaRank + two-tower features** | **0.708** | **0.356** | **0.393** | **0.452** |

**Are the gains real?** The table below gives paired bootstrap 95% confidence intervals, resampling impressions 2,000 times.

| Comparison | AUC gain [95% CI] | nDCG@10 gain [95% CI] |
|---|---|---|
| Reranker vs popularity | +0.187 [0.183, 0.191] | +0.144 [0.141, 0.148] |
| Reranker vs two-tower (transformer) alone | +0.055 [0.053, 0.058] | +0.045 [0.043, 0.047] |
| Reranker with vs without neural features | +0.032 [0.030, 0.034] | +0.021 [0.019, 0.023] |

The last row is the ablation. Removing the two-tower scores costs the reranker 0.032 AUC, so the neural model adds signal that popularity and category features do not.

### Cold start: articles never seen in training

**25.1% of test clicks go to articles published after the training window.** Popularity cannot rank these articles at all. The table shows AUC when only new articles are ranked, over 29,632 impressions.

| Model | AUC on new articles |
|---|---|
| Popularity | 0.500 (chance) |
| Two-tower, transformer | 0.653 |
| **Full reranker** | **0.679** |

The two-tower model handles new articles because it scores them from their content (title, category, entities), not their click history.

### By reader history length (AUC)

| Reader history | Impressions | Popularity | Two-tower | Reranker |
|---|---|---|---|---|
| No history | 1,101 | 0.515 | 0.569 | 0.635 |
| 1–9 clicks | 10,030 | 0.535 | 0.625 | 0.689 |
| 10+ clicks | 25,470 | 0.516 | 0.667 | 0.719 |

### Retrieval over the full inventory

This test ranks all 5,369 articles shown on the test day for each reader, measured over 54,127 clicks.

| K | Two-tower Recall@K | Popularity Recall@K |
|---|---|---|
| 10 | 1.7% | 0.3% |
| 50 | 6.5% | 1.2% |
| 100 | 10.5% | 2.7% |

At K=100, the two-tower model retrieves **3.9x** as many clicked articles as popularity.

### Real-time serving

These numbers come from replaying 443 real test-day clicks from 300 held-out readers: 886 requests with 0 errors.

| | p50 | p95 |
|---|---|---|
| Click → user vector update | 4.2 ms | 6.3 ms |
| Top-10 recommendation over 5,369 articles | 5.1 ms | 6.4 ms |

The test ran in process through the FastAPI test client, on a 2-vCPU CPU machine with no network hop.

## How it works

**Data split**

- **Training:** two-tower training uses only Nov 9–14 impressions (156,965 impressions, 231,530 click samples).
- **Validation and test:** test-day (Nov 15) readers are split into two disjoint halves by a hash of the reader ID.
  - **Half 0** selects the training epoch and trains the reranker, with an inner reader split for early stopping.
  - **Half 1** is used only for the numbers above.
- **No vocabulary leakage:** the word vocabulary and article statistics come from the training period only.

**News tower**

- Title words go through multi-head self-attention, then additive attention pooling.
- Category and subcategory embeddings are added.
- So is the mean of MIND's 100-d TransE Wikidata entity vectors for each article.
- Word embeddings are trained from scratch.

**User towers**

- **Transformer:** a transformer encoder over the last 50 clicks, with recency position embeddings, followed by attention pooling.
- **Mean-pool baseline:** the average of the clicked-article vectors from the same trained news tower. Because both towers share the news encoder, the comparison isolates the user tower.

**Training**

- Sampled softmax with 1 clicked article and 4 unclicked articles from the same impression.
- Adam optimizer.
- 3 epochs, keeping the best epoch on validation AUC (epoch 2).

**Reranker features**

- Two-tower scores, plus their within-impression z-scores and percentile ranks.
- Train-period clicks, impressions and smoothed CTR.
- A new-article flag.
- Category and subcategory affinity with the reader's history.
- Entity cosine similarity between the candidate and the reader's history.
- History length.

**Leakage check:** the number of candidates in an impression is deliberately left out. It tracks the label rate and inflated AUC in an earlier version.

## Limitations

- **Popularity baseline:** it is built from train-period clicks only. A baseline that used test-day clicks would be stronger but would leak labels. With no history, every new article scores zero, so popularity is at chance on cold-start articles by construction.
- **Most of the lift comes from feature engineering.** The reranker without neural features already reaches 0.676 AUC. The two-tower scores add a further 0.032.
- **No pretrained text encoder:** word embeddings are learned from scratch. A pretrained encoder such as BERT would likely raise the two-tower numbers.
- **Small dataset:** results are on MIND-small, a 50,000-user sample, not full MIND.
- **Latency:** it was measured in process. A deployed service would add network time.

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh        # downloads data (SHA-256 checked), trains, evaluates, runs tests (~75 min on 2 CPUs)
```

| Path | Contents |
|---|---|
| `src/prep.py` | Parsing, vocabulary, user split |
| `src/model.py` | News and user towers |
| `src/train_twotower.py` | Training and epoch selection |
| `src/score_meanpool.py` | Mean-pool baseline |
| `src/rerank.py` | Baselines, reranker, bootstrap, cold start, retrieval |
| `src/serve.py` | FastAPI service |
| `src/latency.py` | Replay latency test |
| `tests/` | 10 pytest tests |
| `results/` | All metrics as JSON, plus run logs |
| `artifacts/` | Trained two-tower weights and the LightGBM reranker |

## Data

MIND-small (Wu et al., ACL 2020) comes from the Microsoft News Dataset, under Microsoft's research license. Microsoft's download host was unreachable from the build machine, so the zips come from a public GitHub mirror. They are verified against these SHA-256 hashes:

- train: `a966e5138ad103376e9817e02395719bf1c62ec56e6e98c30d46fbb991a7fafa`
- dev: `b315cde1c9b9d45008b5a7c4b2e1f87647659f09f74892ae3899c0005d5d6155`
