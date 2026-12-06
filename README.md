# Intimates Site Search & Size-Aware Recommendations

Search ranking, size/fit-aware recommendations and fit-risk prediction for an
online intimates / sleep / lounge store, built and evaluated on public data:

| Source | What it gives | Size |
|---|---|---|
| Amazon Shopping Queries (ESCI), Reddy et al. 2022 | real shopper queries with **human relevance labels** (Exact / Substitute / Complement / Irrelevant) | 1,068 intimates queries, 20,255 judged pairs, 16,637 products |
| Rent the Runway fit data, Misra et al. RecSys 2018 | real rentals with **fit feedback** (small / fit / large) and the renter's bust size, body type, height, weight | 192,544 orders, 105,571 customers, 5,850 items, 2010-2018 |

The intimates subset is every US query whose text names an intimates, sleep or
lounge product (bra, bralette, lingerie, panties, thong, bodysuit, pajamas,
robe, boxer briefs, shapewear, ...). Source file hashes are in `data/manifest.json`.

## Results

### 1. Site search (ESCI official test split, 216 queries)

| Ranker | NDCG@10 | Exact in top 4 | Irrelevant in top 4 |
|---|---|---|---|
| Random order | 0.830 | 68.9% | 8.5% |
| BM25, title only | 0.900 | 81.1% | 5.7% |
| BM25, multi-field (ElasticSearch query) | 0.900 | 81.1% | 6.0% |
| **BM25 + LightGBM LambdaRank reranker** | **0.908** | **82.9%** | **5.1%** |

* Reranker vs offline multi-field BM25: NDCG@10 +0.0078, 95% bootstrap CI
  [+0.0006, +0.0152]; better on 66 queries, worse on 51. Against live
  ElasticSearch BM25 the gain is not significant (section 6), so treat it as
  small and uncertain. The drop in irrelevant results is not significant either.
* Strongest features: query-term coverage, relative BM25 within the result
  set, character n-gram title similarity, plus fashion rules (gender and
  kids/adult mismatch, plus-size and multi-pack match).
* Training on 12,000 extra general Amazon queries did **not** help
  (validation NDCG 0.940 vs 0.942 intimates-only), so the category-only model was kept.
* Full-catalog BM25 retrieval finds 52% of human-labelled Exact products in the
  top 100 (21% in the top 10). This undercounts: unjudged products in the
  catalog that are also relevant count as misses.

### 2. Size-aware recommendations (Rent the Runway, time split)

History before 2017-07-01, test rentals 2017-07-01 to 2018-01-08 (19,338
customers, of whom 13,512 are first-time). Blend weights chosen on a
2017-04 to 2017-06 validation window, then frozen.

| Policy | First-time HR@10 | First-time NDCG@10 | Returning NDCG@10 | Expected misfit of recs (all customers) |
|---|---|---|---|---|
| Trending popularity | 3.66% | 0.0160 | 0.0100 | 22.0% |
| **Popularity + body-profile neighbours** | **4.43%** | **0.0208** | 0.0100 | 22.3% |
| Same + fit-risk penalty | 4.05% | 0.0202 | 0.0093 | **17.9%** |

* Body-profile neighbours (the 200 customers closest in height, weight, band,
  cup, body type and age who reported "fit") lift first-time NDCG@10 by +30%
  (+0.0048, 95% CI [+0.0035, +0.0061]). That is the cold-start case a size quiz
  solves: no purchase history, only a profile.
* Returning customers: neither item-to-item co-rental nor profile neighbours
  beat popularity on validation, so returning customers stay on popularity.
  Rentals here are driven by events (weddings, vacations), not repeated taste.
* Fit-risk penalty: cuts the expected misfit of what is shown from 22.3% to
  17.9% (-4.4 points), at a cost of 3.8% NDCG. On validation it also raised
  hits the renter said fit; that **did not replicate** on test (-0.19 points,
  CI excludes 0). It's a product decision (fewer bad-fit returns vs a little
  relevance), not a free win.

### 3. Fit-risk / size-advice model (same time split, 28,830 test orders on known items)

| Model | Misfit AUC | Log loss | Small-vs-large direction AUC |
|---|---|---|---|
| Item's own fit history (what a "runs small" badge shows) | 0.658 | 0.663 | 0.890 |
| **LightGBM: body profile + item history + chosen size** | **0.669** | **0.643** | **0.905** |
| LightGBM without the chosen size | 0.644 | 0.659 | 0.894 |

* With the chosen size, AUC +0.011 (95% CI [+0.006, +0.016]) over item history;
  log loss 3.1% lower. Without the size it loses to item history, so the
  customer's size choice is what makes personal fit advice possible.
* The riskiest 10% of orders flagged by the model had a 55.3% misfit rate vs
  26.4% overall (2.1x); item history alone flags a 54.0% set.
* Calibrated: predicted vs actual misfit per risk decile in
  `outputs/tableau/fit_calibration.csv` (top decile 59.9% predicted / 55.3% actual).
* Training rows use leave-one-out item statistics. A first version without it
  leaked each row's own label through the item features (early-stopped at ~20
  rounds); fixed and covered by a unit test.

### 4. Event tracking (Segment Spec)

`segment/tracking_plan.json` defines `identify` (size-profile traits),
`Products Searched`, `Product List Viewed` and `Order Completed` (with
`fit_feedback`) as JSON Schemas, following Segment's V2 E-commerce spec. All
386,156 replayed events (192,544 real orders + profiles, 1,068 real queries)
pass the plan with 0 violations. They are flattened into the per-event
warehouse tables Segment's warehouse loader creates (`identifies`,
`order_completed`, `products_searched` in DuckDB), and the recommender's
training table is rebuilt from them **exactly**. No live Segment workspace was
used; sending is one `analytics.track()` call per event with a write key.

### 5. A/B test plan

Rolling out profile recommendations to first-time visitors: measured offline
hit rate 3.66% → 4.43% (+21%) needs **10,254 customers per arm** (alpha 0.05,
power 0.8, two-sided). MDE table for 5k-100k per arm in `outputs/ab_mde_table.csv`.
Guardrail: expected misfit of shown items must not rise more than 1 point.
The offline hit rate is a proxy; the live conversion rate will differ.

### 6. ElasticSearch

`es/index_mapping.json` is the index: custom analyzer (possessive + light
English stemming, ASCII folding, shopper-vocabulary synonyms such as
pjs → pajama, nightie → nightgown), BM25 k1=1.2 b=0.75. `es/search_query.json`
is the multi-field query (title^3, brand^2, bullets, description^0.5).
`src/es_eval.py` bulk-loads the catalog, runs every test query against the live
cluster and reranks ElasticSearch's results with the LightGBM model.

**Live run** (ElasticSearch 8.15.3, single node on a temporary EC2
c7i.2xlarge, `aws/user_data.sh`; full results in `outputs/es_metrics.json`):

| Metric | Value |
|---|---|
| Products indexed | 16,637 in 2.8 s (bulk API) |
| Search latency, top-100 | p50 5.9 ms, p95 9.3 ms |
| Exact products found in top 10 / 50 / 100 | 21.6% / 42.2% / 51.0% |
| NDCG@10, ElasticSearch BM25 | 0.902 |
| NDCG@10, ElasticSearch BM25 + LambdaRank rerank | 0.908 |
| Agreement with offline BM25 scores (Spearman) | 0.976 |

* Against **live** ElasticSearch, the reranker gain is +0.0068 NDCG@10 with a
  95% CI of [-0.0020, +0.0158]: **not significant**. ElasticSearch's own BM25
  (0.902) is slightly stronger than the offline BM25 (0.900) the reranker was
  compared with above, which shrinks the gap. Read the reranker as a small,
  uncertain gain, not a proven one.
* The instance rebuilt the data from the same public files (checksums match
  `data/manifest.json`) and retrained the reranker with its own library
  versions (Python 3.9); that model scored 0.9085 vs 0.9077 here, so results
  are close but not bit-identical across environments.

## Tableau

Extracts in `outputs/tableau/` (`.hyper` + `.csv`):
`search_per_query` (ranker x query), `recs_by_segment`, `fit_tradeoff`
(fit penalty vs accuracy, validation), `fit_calibration` (risk deciles).

## What was tuned on what

* Search: model choice and early stopping on 20% of training queries. Two
  feature rounds (synonyms + character n-grams, then relative BM25) were added
  after the first test-set read, so the test set was looked at three times.
* Recommender: all weights and the fit penalty chosen on the validation window.
  The fit-penalty rule was first "largest penalty within 2% NDCG" (picked none),
  then changed on validation to "maximise hits that fit"; test was scored once
  after that.
* First-time policy shows an item-kNN weight of 1.0; it has no effect (new
  customers have no history), so it's equivalent to popularity + profile 0.5.

## Limitations

* Rent the Runway is dress rental, not lingerie. It's used because it's the
  public dataset with real fit feedback and bust-size profiles; the method
  (profile neighbours, item fit history, size-aware risk) carries over.
* ESCI judged pools are mostly relevant (74% Exact), so ranking headroom is small.
* No online traffic: all results are offline replays of logged behaviour.

## Run

```bash
pip install -r requirements.txt
cd src
python prepare_data.py        # needs data_raw/ (ESCI parquet, RTR json.gz)
python search_ranking.py
python run_fit_model.py
python recommender.py
python segment_events.py
python ab_plan.py
python tableau_extracts.py
ES_URL=http://localhost:9200 python es_eval.py
cd .. && python -m pytest -q tests     # 7 tests
```
