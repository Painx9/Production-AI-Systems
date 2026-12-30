import math
from collections import defaultdict
from typing import Iterable

def recall_at_k(retrieved_ids: list[str], target_id: str, k: int = 10) -> float:
    return 1.0 if target_id in retrieved_ids[:k] else 0.0

def reciprocal_rank(retrieved_ids: list[str], target_id: str) -> float:
    try:
        rank = retrieved_ids.index(target_id) + 1
        return 1.0 / rank
    except ValueError:
        return 0.0

def ndcg_at_k(retrieved_ids: list[str], target_id: str, k: int = 10) -> float:
    top_k = retrieved_ids[:k]
    if target_id not in top_k:
        return 0.0
    rank = top_k.index(target_id) + 1
    return 1.0 / math.log2(rank + 1)

def evaluate_predictions(eval_rows: list[dict], predictions: dict[str, list[str]], k: int = 10) -> dict:
    """Computes overall and per-query-type / per-category retrieval metrics."""
    overall = {"recall@10": [], "mrr": [], "ndcg@10": []}
    by_query_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"recall@10": [], "mrr": [], "ndcg@10": []})
    by_category: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"recall@10": [], "mrr": [], "ndcg@10": []})
    failures = []

    for row in eval_rows:
        eid = row["eval_id"]
        target_doc = row["doc_id"]
        retrieved = predictions.get(eid, [])

        r_k = recall_at_k(retrieved, target_doc, k=k)
        mrr = reciprocal_rank(retrieved, target_doc)
        ndcg = ndcg_at_k(retrieved, target_doc, k=k)

        overall["recall@10"].append(r_k)
        overall["mrr"].append(mrr)
        overall["ndcg@10"].append(ndcg)

        qt = row.get("query_type", "unknown")
        cat = row.get("category", "unknown")
        for bucket in (by_query_type[qt], by_category[cat]):
            bucket["recall@10"].append(r_k)
            bucket["mrr"].append(mrr)
            bucket["ndcg@10"].append(ndcg)

        if r_k == 0.0:
            failures.append({
                "eval_id": eid,
                "doc_id": target_doc,
                "query_type": qt,
                "category": cat,
                "query": row["query"],
                "top_5_retrieved": retrieved[:5],
            })

    def _avg(vals: Iterable[float]) -> float:
        vals_list = list(vals)
        return round(sum(vals_list) / len(vals_list), 4) if vals_list else 0.0

    return {
        "overall": {m: _avg(v) for m, v in overall.items()},
        "by_query_type": {qt: {m: _avg(v) for m, v in vals.items()} for qt, vals in by_query_type.items()},
        "by_category": {cat: {m: _avg(v) for m, v in vals.items()} for cat, vals in by_category.items()},
        "num_failures": len(failures),
        "failures": failures,
    }