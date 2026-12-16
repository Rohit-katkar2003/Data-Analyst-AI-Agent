"""CLI: run the evaluation suite.

    python -m evals.run_evals --limit 2
    python -m evals.run_evals --judge
"""
from __future__ import annotations

import argparse
import asyncio
import json

from evals.runner import run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the data-analyst evaluation suite")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N cases")
    parser.add_argument("--judge", action="store_true", help="Add LLM-as-judge scores")
    parser.add_argument("--dataset", default=None, help="Path to the CSV dataset")
    args = parser.parse_args()

    def progress(event: dict) -> None:
        if event.get("stage") == "running":
            print(f"[{event['index']}/{event['total']}] {event['case']} ...", flush=True)
        elif event.get("stage") == "completed":
            print("Done.", flush=True)

    result = asyncio.run(
        run_evaluation(limit=args.limit, judge=args.judge, dataset_path=args.dataset, progress=progress)
    )
    print(json.dumps(result["summary"], indent=2))
    print(f"JSON: {result['json_path']}")
    print(f"Markdown: {result['md_path']}")


if __name__ == "__main__":
    main()
