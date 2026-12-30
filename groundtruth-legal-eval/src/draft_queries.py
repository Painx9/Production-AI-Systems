import json
import os
import time
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

class QueryDraft(BaseModel):
    query: str = Field(description="A realistic legal research question an attorney would ask.")
    query_type: Literal["fact_lookup", "legal_reasoning", "cross_concept"] = Field(
        description="The category of legal research question."
    )

def draft_queries(
    candidates_path: str = "data/golden/golden_candidates.json",
    output_path: str = "data/golden/golden_drafts.json",
    limit: int = 100,
) -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY in .env file.")

    client = genai.Client(api_key=api_key)
    in_file = Path(candidates_path)
    out_file = Path(output_path)

    with in_file.open("r", encoding="utf-8") as f:
        candidates = json.load(f)[:limit]

    # Resume support: load existing drafts if already partially completed
    if out_file.exists():
        with out_file.open("r", encoding="utf-8") as f:
            drafts = {row["eval_id"]: row for row in json.load(f)}
    else:
        drafts = {}

    query_types_cycle = ["fact_lookup", "legal_reasoning", "cross_concept"]

    for idx, item in enumerate(candidates):
        eid = item["eval_id"]
        if eid in drafts and drafts[eid].get("query"):
            continue

        target_type = query_types_cycle[idx % 3]
        prompt = f"""You are a senior legal researcher building a retrieval evaluation benchmark.
Read the following court opinion excerpt (Category: {item['category']}).
Write ONE realistic attorney search query that this excerpt directly answers.

Strict Rules:
- Target query_type: "{target_type}"
  * fact_lookup: asks about a specific rule, party, regulation, or procedural finding.
  * legal_reasoning: asks why the court reached a conclusion or applied a standard.
  * cross_concept: paraphrase the legal issue in general terms WITHOUT copying unusual names or exact 3-word phrases from the excerpt (this tests semantic search, not keyword matching).
- Keep the query concise (10 to 25 words).
- Do NOT mention "this excerpt" or "the passage".

Excerpt:
{item['ground_truth_passage']}
"""
        # Retry up to 3 times on 429 (rate limit) or 503 (temporary spike)
        success = False
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=QueryDraft,
                        temperature=0.3,
                    ),
                )
                parsed = json.loads(response.text)
                item["query"] = parsed["query"].strip()
                item["query_type"] = parsed["query_type"]
                item["human_verified"] = False
                item["review_notes"] = "drafted_pending_human_review"
                drafts[eid] = item

                print(f"[{idx+1}/{len(candidates)}] {eid} ({item['query_type']}): {item['query']}")
                success = True
                break
            except Exception as e:
                err_str = str(e)
                wait_time = 60 if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str else 10
                print(f"Error on {eid} (attempt {attempt+1}/3): {e}. Waiting {wait_time}s before retrying...")
                time.sleep(wait_time)

        if not success:
            print(f"Skipping {eid} after 3 failed attempts.")

        # Save after every 5 items so you never lose progress
        if (idx + 1) % 5 == 0 or (idx + 1) == len(candidates):
            ordered = [drafts[k] for k in sorted(drafts.keys())]
            with out_file.open("w", encoding="utf-8") as f:
                json.dump(ordered, f, indent=2, ensure_ascii=False)

        # Stay safely under the 15 requests/minute free-tier limit
        time.sleep(4.5)

    ordered = [drafts[k] for k in sorted(drafts.keys())]
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(ordered, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Saved {len(ordered)} drafted pairs to {out_file.resolve()}")

if __name__ == "__main__":
    draft_queries(limit=100)