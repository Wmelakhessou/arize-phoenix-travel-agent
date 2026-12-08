"""Export spans from Phoenix to files in data/ (assignment step 4).

Pulls every span of a project through the Phoenix client (REST API) into a pandas
DataFrame (one row per span, OpenInference attributes as columns) and writes:
  - data/spans_<project>.parquet  lossless, keeps types; reload with pd.read_parquet
  - data/spans_<project>.csv      human-readable / opens in a spreadsheet

Usage:
    poetry run python scripts/export_spans.py                    # project travel-agent
    poetry run python scripts/export_spans.py --project review-scratch
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # make tracing.py importable from scripts/

from phoenix.client import Client  # noqa: E402

from tracing import phoenix_base_url  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=os.getenv("PHOENIX_PROJECT_NAME", "travel-agent"))
    args = parser.parse_args()

    client = Client(base_url=phoenix_base_url())
    spans = client.spans.get_spans_dataframe(project_identifier=args.project, limit=100_000, timeout=60)
    if spans.empty:
        sys.exit(f"No spans found in project '{args.project}' at {phoenix_base_url()}. Nothing written.")

    out_dir = ROOT / "data"
    out_dir.mkdir(exist_ok=True)
    parquet_path = out_dir / f"spans_{args.project}.parquet"
    csv_path = out_dir / f"spans_{args.project}.csv"
    spans.to_parquet(parquet_path)
    spans.to_csv(csv_path)

    print(f"Exported {len(spans)} spans from {spans['context.trace_id'].nunique()} traces "
          f"(project '{args.project}')")
    print("Span kinds:", spans["span_kind"].value_counts().to_dict())
    print(f"-> {parquet_path.relative_to(ROOT)}\n-> {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
