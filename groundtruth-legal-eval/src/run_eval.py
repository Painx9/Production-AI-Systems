import json
import time
from pathlib import Path
from src.metrics import evaluate_predictions
from src.retriever import LegalRetriever

CONFIGS = [
    {"name": "dense_1000", "chunk_size": 1000, "overlap": 150, "mode": "dense_only"},
    {"name": "hybrid_1000", "chunk_size": 1000, "overlap": 150, "mode": "hybrid"},
    {"name": "hybrid_rerank_1000", "chunk_size": 1000, "overlap": 150, "mode": "hybrid_rerank"},
    {"name": "hybrid_rerank_1600", "chunk_size": 1600, "overlap": 200, "mode": "hybrid_rerank"},
]

def run_benchmark(
    corpus_path: str = "data/raw/legal_corpus.json",
    golden_path: str = "data/golden/golden_set.json",
    report_path: str = "reports/eval_results.json",
) -> None:
    with Path(corpus_path).open("r", encoding="utf-8") as f:
        corpus = json.load(f)
    with Path(golden_path).open("r", encoding="utf-8") as f:
        golden_rows = json.load(f)

    # Cache retriever instances by chunk_size so we don't re-embed unnecessarily
    retrievers: dict[tuple[int, int], LegalRetriever] = {}
    all_results = {}

    for cfg in CONFIGS:
        key = (cfg["chunk_size"], cfg["overlap"])
        if key not in retrievers:
            retrievers[key] = LegalRetriever(
                corpus=corpus,
                chunk_size=cfg["chunk_size"],
                overlap=cfg["overlap"],
            )
        retriever = retrievers[key]

        print(f"\nRunning {cfg['name']} on {len(golden_rows)} queries...")
        t0 = time.perf_counter()
        predictions = {}
        for row in golden_rows:
            predictions[row["eval_id"]] = retriever.retrieve(
                query=row["query"], mode=cfg["mode"], top_k=10, candidate_k=30
            )
        elapsed = round(time.perf_counter() - t0, 2)

        metrics = evaluate_predictions(golden_rows, predictions, k=10)
        metrics["config"] = cfg
        metrics["elapsed_seconds"] = elapsed
        all_results[cfg["name"]] = metrics

        ov = metrics["overall"]
        print(
            f"  -> Recall@10: {ov['recall@10']:.4f} | MRR: {ov['mrr']:.4f} | "
            f"nDCG@10: {ov['ndcg@10']:.4f} | Failures: {metrics['num_failures']} | Time: {elapsed}s"
        )

    out_file = Path(report_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n=== COMPARISON TABLE ===")
    print("| Config | Chunk Size | Mode | Recall@10 | MRR | nDCG@10 | Failures | Time (s) |")
    print("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
    for name, res in all_results.items():
        cfg = res["config"]
        ov = res["overall"]
        print(
            f"| {name} | {cfg['chunk_size']} | {cfg['mode']} | "
            f"{ov['recall@10']:.4f} | {ov['mrr']:.4f} | {ov['ndcg@10']:.4f} | "
            f"{res['num_failures']} | {res['elapsed_seconds']} |"
        )

    # Identify best config by Recall@10 then MRR
    best_name = max(
        all_results.keys(),
        key=lambda k: (all_results[k]["overall"]["recall@10"], all_results[k]["overall"]["mrr"]),
    )
    best = all_results[best_name]
    print(f"\n=== BEST CONFIG: {best_name} — BY QUERY TYPE ===")
    for qt, m in best["by_query_type"].items():
        print(f"  - {qt}: Recall@10={m['recall@10']:.4f}, MRR={m['mrr']:.4f}, nDCG@10={m['ndcg@10']:.4f}")

    print(f"\n=== TOP 5 FAILING QUERIES ({best_name}) ===")
    for f_item in best["failures"][:5]:
        print(f"  [{f_item['eval_id']}] ({f_item['query_type']} | {f_item['category']}) Target: {f_item['doc_id']}")
        print(f"    Query: {f_item['query']}")
        print(f"    Top 5 Retrieved: {f_item['top_5_retrieved']}")

    print(f"\nSaved full report to {out_file.resolve()}")

if __name__ == "__main__":
    run_benchmark()