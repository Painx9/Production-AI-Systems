import json
from collections import Counter
from pathlib import Path

def validate_and_promote(
    drafts_path: str = "data/golden/golden_drafts.json",
    golden_path: str = "data/golden/golden_set.json",
) -> None:
    in_file = Path(drafts_path)
    out_file = Path(golden_path)

    with in_file.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    assert len(rows) > 0, "Dataset is empty!"
    seen_ids = set()
    seen_queries = set()
    issues = []

    for r in rows:
        eid = r.get("eval_id", "")
        q = (r.get("query") or "").strip()
        p = (r.get("ground_truth_passage") or "").strip()

        if eid in seen_ids:
            issues.append(f"Duplicate eval_id: {eid}")
        seen_ids.add(eid)

        if not q or len(q) < 15:
            issues.append(f"{eid}: Query too short or empty.")
        if q.lower() in seen_queries:
            issues.append(f"{eid}: Duplicate query text.")
        seen_queries.add(q.lower())

        if not p or len(p) < 100:
            issues.append(f"{eid}: Ground truth passage too short or empty.")

    if issues:
        print("Validation FAILED with issues:")
        for issue in issues[:20]:
            print(f"  - {issue}")
        raise SystemExit(1)

    print(f"Validation PASSED for {len(rows)} rows across {len(set(r['doc_id'] for r in rows))} unique filings.")
    print("\nQuery Type Distribution:")
    for k, v in Counter(r["query_type"] for r in rows).items():
        print(f"  - {k}: {v}")

    print("\nLegal Category Distribution:")
    for k, v in Counter(r["category"] for r in rows).most_common():
        print(f"  - {k}: {v}")

    # Save versioned golden set
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"\nPromoted clean dataset to {out_file.resolve()}")

if __name__ == "__main__":
    validate_and_promote()