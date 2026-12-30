# Production AI Systems

A monorepo of six production-oriented AI engineering systems, each built around a real-world company problem with **measurable evaluation harnesses, quantitative benchmarks, automated ship gates, and documented engineering tradeoffs**.

> **Core rule:** A project only counts when it has an eval, a number, and a tradeoff you can defend out loud.

## System Roadmap & Status

|   #    | System                                      | Domain & Problem                                    | Core Capability                                                                   |   Status    |
| :----: | :------------------------------------------ | :-------------------------------------------------- | :-------------------------------------------------------------------------------- | :---------: |
| **04** | [**Groundtruth**](./groundtruth-legal-eval) | Legal research assistant over Supreme Court filings | Retrieval evaluation harness (`Recall@10`, `MRR`, `nDCG@10`) & CI regression gate | **Shipped** |
| **01** | `Fieldnote`                                 | Commercial HVAC field service assistant             | Multimodal RAG (manuals, charts, photos, audio)                                   |   Planned   |
| **02** | `Casefile`                                  | Regional auto insurer claims triage                 | Multi-agent orchestration with bounded state & approval gates                     |   Planned   |
| **03** | `Warmstart`                                 | E-commerce support assistant (400k queries/mo)      | Semantic & exact-match LLM caching with precision tuning                          |   Planned   |
| **05** | `Slotfill`                                  | Freight brokerage invoice extraction                | LoRA fine-tuning vs. prompted baseline on strict schemas                          |   Planned   |
| **06** | `Doorman`                                   | Recruiting agent reading candidate uploads          | Prompt injection guardrails & tool-level policy controls                          |   Planned   |

---

## Featured Completed System: Groundtruth (`groundtruth-legal-eval`)

Reproducible retrieval evaluation and CI regression harness built over 80 US Supreme Court opinions (`coastalcph/lex_glue` `scotus` split) and a **100-pair categorized golden dataset** (`fact_lookup`, `legal_reasoning`, `cross_concept`).

### Headline Results

| Config               | Chunk Size | Mode                            | Recall@10  |    MRR     |  nDCG@10   | Failures | Latency (s) |
| :------------------- | :--------: | :------------------------------ | :--------: | :--------: | :--------: | :------: | :---------: |
| `dense_1000`         |    1000    | `dense_only`                    | **0.9900** |   0.8283   |   0.8671   |  **1**   |  **1.88**   |
| `hybrid_1000`        |    1000    | `hybrid` (Dense + BM25 RRF)     |   0.9700   |   0.8647   |   0.8909   |    3     |    3.46     |
| `hybrid_rerank_1000` |    1000    | `hybrid_rerank` (Cross-Encoder) |   0.9800   | **0.9182** | **0.9334** |    2     |    66.69    |
| `hybrid_rerank_1600` |    1600    | `hybrid_rerank` (Cross-Encoder) |   0.9800   |   0.8848   |   0.9086   |    2     |    95.71    |

- **Key tradeoff:** `dense_1000` achieves the highest `Recall@10` (**0.9900**) in **1.88s**, making it ideal for fast CI gating. Adding a cross-encoder (`hybrid_rerank_1000`) boosts top-1 ranking significantly (`MRR` `0.8283 → 0.9182`), at the cost of a ~35x CPU latency increase.
- **CI regression gate:** Wired via GitHub Actions (`.github/workflows/groundtruth-ci.yml`) and `pytest`—automatically fails pull requests if `Recall@10` drops by more than `0.01` below the `0.9900` baseline.

See [`groundtruth-legal-eval/README.md`](./groundtruth-legal-eval/README.md) for full methodology, category breakdowns, and error analysis.

---

## Repository Structure

```text
Production-AI-Systems/
├── .github/workflows/
│   └── groundtruth-ci.yml        # Automated CI regression gate for Groundtruth
├── groundtruth-legal-eval/       # Project 04: Retrieval eval & CI harness
│   ├── data/golden/              # Versioned 100-pair golden benchmark
│   ├── reports/                  # Generated JSON benchmark reports
│   ├── src/                      # Ingestion, retrieval, metrics, eval runner
│   └── tests/                    # Regression gate pytest suite
├── .gitignore
└── README.md
```
