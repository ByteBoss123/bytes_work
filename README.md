# Applied ML and Analytics Projects

Five projects on real public data. Each folder has its own README with the data source, method, results and limitations.

| Project | Question | Result | Stack |
|---|---|---|---|
| [News recommender](news-recommender/) | Can a two-stage model rank news better than popularity, including brand-new articles? | 0.708 AUC vs 0.521 for popularity on held-out readers; 0.679 on articles never seen in training | PyTorch, LightGBM, FastAPI |
| [Search ranking and size-aware recommendations](search-ranking-size-recommender/) | Does learning-to-rank improve fashion search? | NDCG@10 0.908 vs 0.900 for BM25, a small and uncertain gain | LightGBM, Elasticsearch, AWS |
| [Prior-authorization forecast](pharmacy-prior-auth-forecast/) | Which Medicare Part D drugs will need prior authorization next year? | 0.995 ROC-AUC on 1.12M pairs, but no better than carrying last year's rule forward at the operating point, so the simpler rule is recommended | scikit-learn, SQL, Docker, AWS Lambda |
| [Incident process mining](incident-process-mining/) | What slows down IT incident resolution? | Incidents arriving off-hours wait 1.82x as long in queues; the apparent "ping-pong" effect mostly disappears once time at risk is handled | DuckDB SQL, statsmodels |
| [Speaker-aware speech LLM](speaker-aware-speech-llm/) | Can one model go from audio to transcript and intent? | Training and evaluation code with tests; no results are committed yet | PyTorch, Whisper, Qwen, LoRA, GRPO |

## Run the tests

The first four projects are tested on every push to `main` (see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)). To run one locally:

```bash
cd news-recommender
pip install -r requirements.txt pytest
python -m pytest -q
```

`incident-process-mining` needs its pipeline run first; the steps are in its README.
