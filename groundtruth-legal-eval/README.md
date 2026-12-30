# Groundtruth — Retrieval Evaluation & CI Regression Harness

A reproducible retrieval evaluation framework and automated CI regression gate built for a legal research assistant over real US Supreme Court opinions (`coastalcph/lex_glue` `scotus` split).

Instead of eyeballing a handful of queries and guessing whether a chunking or reranking change helped, Groundtruth evaluates every retrieval configuration against a **100-pair categorized golden dataset** and **fails the pull request automatically** if `Recall@10` drops by more than 1 point (`0.01`).

## Benchmark Results (100 Queries across 68 Filings)

| Config               | Chunk Size | Mode                            | Recall@10  |    MRR     |  nDCG@10   | Failures | Latency (s) |
| :------------------- | :--------: | :------------------------------ | :--------: | :--------: | :--------: | :------: | :---------: |
| `dense_1000`         |    1000    | `dense_only`                    | **0.9900** |   0.8283   |   0.8671   |  **1**   |  **1.88**   |
| `hybrid_1000`        |    1000    | `hybrid` (Dense + BM25 RRF)     |   0.9700   |   0.8647   |   0.8909   |    3     |    3.46     |
| `hybrid_rerank_1000` |    1000    | `hybrid_rerank` (Cross-Encoder) |   0.9800   | **0.9182** | **0.9334** |    2     |    66.69    |
| `hybrid_rerank_1600` |    1600    | `hybrid_rerank` (Cross-Encoder) |   0.9800   |   0.8848   |   0.9086   |    2     |    95.71    |

### Breakdown by Query Type (`dense_1000` Baseline)

- **fact_lookup** (34 queries): `Recall@10 = 1.0000` | `MRR = 0.9301` | `nDCG@10 = 0.9473`
- **legal_reasoning** (33 queries): `Recall@10 = 1.0000` | `MRR = 0.8490` | `nDCG@10 = 0.8862`
- **cross_concept** (33 queries): `Recall@10 = 0.9697` | `MRR = 0.7026` | `nDCG@10 = 0.7654`

## Engineering Recommendation & Tradeoff

- **For fast CI gates & recall-critical screening:** Ship `dense_1000` (`Recall@10 = 0.9900`, `1.88s` per 100 queries). It keeps 99% of relevant precedents in the top 10 at minimal compute cost.
- **For attorney-facing top-1 precision (when latency budget allows):** Ship `hybrid_rerank_1000` on GPU/accelerated inference. Adding the cross-encoder boosts `MRR` by **+0.0899** (`0.8283 → 0.9182`) and `nDCG@10` to `0.9334`, ensuring the right case appears at rank #1—at the cost of a ~35x latency increase on CPU (`1.88s → 66.69s`).
- **Chunk size finding:** Larger `1600`-character chunks hurt both ranking quality (`MRR` dropped from `0.9182` to `0.8848`) and latency (`95.71s`) due to signal dilution and cross-encoder truncation.

## Error Analysis

- **`eval_069` (`cross_concept` | `Judicial Power` | Target: `scotus_062`):**
  - _Query:_ "What jurisdictional rules apply when a statutory compensation claim involves out-of-state corporate defendants served across different counties within the forum state?"
  - _Why it failed:_ Because `cross_concept` queries intentionally avoid rare statutory keywords and party names, the dense bi-encoder retrieved other venue/jurisdiction filings (`scotus_066`, `scotus_068`, `scotus_017`) that share generic procedural vocabulary rather than the specific state-court service rule.

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the 80-filing corpus (not committed to git)
python src/ingest.py

# 3. Validate the golden evaluation set
python src/validate_golden.py

# 4. Run the 4-configuration retrieval benchmark
python -m src.run_eval

# 5. Run the CI regression gate (fails if Recall@10 drops > 0.01 below 0.9900)
python -m pytest -v -s
```
