"""Command-line interface for Mariphony AI benchmarks."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from mariphony_ai.benchmarks.runner import (
    BenchmarkConfig,
    BenchmarkDatasetName,
    run_benchmark,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the ``mariphony-ai`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="mariphony-ai",
        description="Physics-informed marine bioacoustic ML benchmarks & tools.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser(
        "benchmark",
        help="Run reproducible F1, AUROC, ECE, SI-SDR, and meteorology benchmarks.",
    )
    bench.add_argument(
        "--dataset",
        choices=("reefset", "shipsear", "watkins", "all"),
        default="reefset",
        help="Public mariphony-vault dataset profile to benchmark.",
    )
    bench.add_argument(
        "--live",
        action="store_true",
        help="Fetch live asset via mariphony-vault HTTPS connector (default: offline fixture).",
    )
    bench.add_argument(
        "--live-asset-path",
        default=None,
        help="Relative asset path under the dataset root when --live is enabled.",
    )
    bench.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".mariphony-cache"),
        help="Local cache directory for --live dataset downloads.",
    )
    bench.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    bench.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the ``mariphony-ai`` CLI and return a POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "benchmark":
        datasets: list[BenchmarkDatasetName] = (
            ["reefset", "shipsear", "watkins"]
            if args.dataset == "all"
            else [cast(BenchmarkDatasetName, args.dataset)]
        )
        reports = [
            run_benchmark(
                BenchmarkConfig(
                    dataset=ds,
                    live=bool(args.live),
                    live_asset_path=args.live_asset_path,
                    cache_dir=args.cache_dir,
                    seed=int(args.seed),
                )
            ).model_dump(mode="json")
            for ds in datasets
        ]
        payload: object = reports[0] if len(reports) == 1 else {"reports": reports}
        rendered = json.dumps(payload, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
