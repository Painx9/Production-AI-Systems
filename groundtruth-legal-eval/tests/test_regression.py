import json
from pathlib import Path
from src.metrics import evaluate_predictions
from src.retriever import LegalRetriever

# Locked baseline from our benchmark run (dense_1000: Recall@10 = 0.9900)
BASELINE_RECALL_AT_10 = 0.9900
MAX_ALLOWED_DROP = 0.01  # Fail CI if Recall@10 drops by more than 1 point (0.01)

def test_retrieval_regression_gate():
    """Fails CI if Recall@10 on the golden set drops by more than 0.01 vs baseline."""
    golden_path = Path("data/golden/golden_set.json")
    corpus_path = Path("data/raw/legal_corpus.json")

    assert golden_path.exists(), "Missing data/golden/golden_set.json"
    assert corpus_path.exists(), "Missing data/raw/legal_corpus.json"

    with golden_path.open("r", encoding="utf-8") as f:
        golden_rows = json.load(f)
    with corpus_path.open("r", encoding="utf-8") as f:
        corpus = json.load(f)

    # Fast gate uses dense_1000 so CI runs in seconds
    retriever = LegalRetriever(corpus=corpus, chunk_size=1000, overlap=150)
    predictions = {
        row["eval_id"]: retriever.retrieve(row["query"], mode="dense_only", top_k=10)
        for row in golden_rows
    }

    metrics = evaluate_predictions(golden_rows, predictions, k=10)
    current_recall = metrics["overall"]["recall@10"]
    min_required = round(BASELINE_RECALL_AT_10 - MAX_ALLOWED_DROP, 4)

    print(f"Current Recall@10: {current_recall:.4f} | Baseline: {BASELINE_RECALL_AT_10:.4f} | Min Allowed: {min_required:.4f}")
    assert current_recall >= min_required, (
        f"REGRESSION DETECTED: Recall@10 dropped to {current_recall:.4f} "
        f"(below threshold {min_required:.4f}, baseline {BASELINE_RECALL_AT_10:.4f})"
    )