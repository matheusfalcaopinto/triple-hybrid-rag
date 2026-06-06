"""Run deterministic Triple-Hybrid-RAG evaluation suites."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def main() -> int:
    from triple_hybrid_rag.evaluation.harness import run_eval_suite

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="smoke", help="Evaluation suite to run")
    parser.add_argument(
        "--no-network",
        action="store_true",
        help="Require a deterministic suite that does not use network or provider SDKs",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON metrics output path")
    args = parser.parse_args()

    result = run_eval_suite(args.suite, no_network=args.no_network)
    payload = json.dumps(result.to_dict(), sort_keys=True, indent=2) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload, encoding="utf-8")
    print(f"Evaluation suite {result.suite} passed: {result.metrics['pass']}")
    return 0 if result.metrics["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
