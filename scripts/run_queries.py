"""Send the demo query set to the running API, like real users would.

Each request becomes one trace in Phoenix (project: travel-agent).
Requires the API running:  poetry run uvicorn api:app --port 8000

Usage:
    poetry run python scripts/run_queries.py                 # all queries
    poetry run python scripts/run_queries.py --only frustrated  # one category
"""

import argparse
import json
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
QUERIES_FILE = ROOT / "scripts" / "queries.json"
RESULTS_FILE = ROOT / "data" / "query_results.json"
API_URL = "http://localhost:8000/chat"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="run only queries in this category")
    args = parser.parse_args()

    queries = json.loads(QUERIES_FILE.read_text())
    if args.only:
        queries = [q for q in queries if q["category"] == args.only]

    results = []
    with httpx.Client(timeout=120) as client:
        for i, item in enumerate(queries, start=1):
            start = time.perf_counter()
            try:
                response = client.post(API_URL, json={"message": item["query"]})
                response.raise_for_status()
                answer, ok = response.json()["response"], True
            except httpx.HTTPError as exc:
                answer, ok = f"REQUEST FAILED: {exc}", False
            seconds = time.perf_counter() - start

            print(f"[{i:2}/{len(queries)}] {'OK ' if ok else 'ERR'} {seconds:5.1f}s  "
                  f"{item['category']:<22} {item['query'][:60]}")
            results.append({**item, "ok": ok, "seconds": round(seconds, 2), "response": answer})

    # A single-category run gets its own file, so it never overwrites the full demo results.
    results_file = RESULTS_FILE.with_name(f"query_results_{args.only}.json") if args.only else RESULTS_FILE
    results_file.parent.mkdir(exist_ok=True)
    results_file.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n{sum(r['ok'] for r in results)}/{len(results)} succeeded. Responses saved to {results_file.relative_to(ROOT)}")
    print("Open Phoenix: http://localhost:6006  (project: travel-agent)")


if __name__ == "__main__":
    main()
