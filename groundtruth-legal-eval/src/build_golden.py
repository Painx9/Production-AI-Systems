import json
import random
import re
from pathlib import Path

def extract_clean_passages(corpus: list[dict], target_count: int = 100, seed: int = 42) -> list[dict]:
    """Mines substantive paragraphs from legal filings to serve as ground-truth passages."""
    rng = random.Random(seed)
    candidates = []

    for doc in corpus:
        # Split opinion into paragraphs and filter out short headers, citations-only lines, or boilerplate
        raw_paragraphs = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]
        valid_paragraphs = []

        for idx, para in enumerate(raw_paragraphs):
            # Skip the first 2 blocks (usually court headers/counsel lists) and keep substantive paragraphs
            if idx < 2:
                continue
            cleaned = re.sub(r"\s+", " ", para)
            if 350 <= len(cleaned) <= 950:
                valid_paragraphs.append(cleaned)

        # Sample up to 2 passages per document so the 100 pairs span 50+ distinct filings
        if valid_paragraphs:
            sampled = rng.sample(valid_paragraphs, k=min(2, len(valid_paragraphs)))
            for p_idx, passage in enumerate(sampled):
                candidates.append({
                    "eval_id": f"eval_{len(candidates)+1:03d}",
                    "doc_id": doc["doc_id"],
                    "category": doc["category"],
                    "query_type": "legal_reasoning",  # Update during review: fact_lookup | legal_reasoning | cross_concept
                    "query": "",
                    "ground_truth_passage": passage,
                    "human_verified": False,
                    "review_notes": ""
                })

    rng.shuffle(candidates)
    selected = candidates[:target_count]
    # Re-index eval_id cleanly from eval_001 to eval_100
    for i, item in enumerate(selected, start=1):
        item["eval_id"] = f"eval_{i:03d}"

    return selected

def main() -> None:
    raw_path = Path("data/raw/legal_corpus.json")
    out_path = Path("data/golden/golden_candidates.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with raw_path.open("r", encoding="utf-8") as f:
        corpus = json.load(f)

    candidates = extract_clean_passages(corpus, target_count=100, seed=42)

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(candidates, f, indent=2, ensure_ascii=False)

    print(f"Mined {len(candidates)} candidate passages across {len(set(c['doc_id'] for c in candidates))} unique filings.")
    print(f"Saved to {out_path.resolve()}")
    print("\n--- Sample Candidate 1 ---")
    print(json.dumps(candidates[0], indent=2))

if __name__ == "__main__":
    main()