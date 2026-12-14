"""Execute reproducible local benchmarks and write JSON results."""

from __future__ import annotations

import json
from pathlib import Path

from evalforge.benchmarking.runner import run_local_benchmark_sync


def main() -> None:
    res = run_local_benchmark_sync(dataset_size=1000, eval_sample_size=60)
    out = Path("benchmarks/local_benchmark_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
