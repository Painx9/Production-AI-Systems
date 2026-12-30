import json
from pathlib import Path
from datasets import load_dataset

# Map SCOTUS integer labels to readable legal categories for category-level error analysis
ISSUE_AREAS = {
    0: "Criminal Procedure",
    1: "Civil Rights",
    2: "First Amendment",
    3: "Due Process",
    4: "Privacy",
    5: "Attorneys",
    6: "Unions",
    7: "Economic Activity",
    8: "Judicial Power",
    9: "Federalism",
    10: "Interstate Relations",
    11: "Federal Taxation",
    12: "Miscellaneous",
}

def download_legal_corpus(num_docs: int = 80, output_path: str = "data/raw/legal_corpus.json") -> None:
    """Streams real Supreme Court filings from Hugging Face and saves a clean local corpus."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"Streaming {num_docs} legal opinions from coastalcph/lex_glue (scotus)...")
    dataset = load_dataset("coastalcph/lex_glue", "scotus", split="train", streaming=True)

    corpus = []
    for idx, row in enumerate(dataset):
        if idx >= num_docs:
            break

        text = row["text"].strip()
        label_id = int(row["label"])
        corpus.append({
            "doc_id": f"scotus_{idx:03d}",
            "category": ISSUE_AREAS.get(label_id, "Other"),
            "char_length": len(text),
            "text": text,
        })

    with out_file.open("w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(corpus)} documents to {out_file.resolve()}")
    print(f"Sample doc_id: {corpus[0]['doc_id']} | Category: {corpus[0]['category']} | Length: {corpus[0]['char_length']} chars")
    print(f"Preview:\n{corpus[0]['text'][:400]}...\n")

if __name__ == "__main__":
    download_legal_corpus(num_docs=80)