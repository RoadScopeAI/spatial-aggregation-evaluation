"""Render common-timestamp analysis as a compact rebuttal table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def interval(interval: list[float] | None) -> str:
    return "N/A" if interval is None else f"[{interval[0]:+.3f}, {interval[1]:+.3f}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.analysis.read_text(encoding="utf-8"))
    print("| Family | Native model-persistence [95% CI] | Common model slope [95% CI] | Common persistence slope [95% CI] | Common model-persistence [95% CI] | Common pairs |")
    print("|---|---:|---:|---:|---:|---:|")
    for family in payload["families"]:
        name = f"{family['dataset']}/{family['model']}"
        native = family["native"]
        common = family["common_timestamp"]
        pairs = str(family["common_window_horizon_pairs_min"])
        if family["common_window_horizon_pairs_min"] != family["common_window_horizon_pairs_max"]:
            pairs += f"-{family['common_window_horizon_pairs_max']}"
        print(
            f"| {name} | {native['model_minus_persistence']:+.3f} {interval(native['model_minus_persistence_ci'])} "
            f"| {common['model_slope']:+.3f} {interval(common['model_ci'])} "
            f"| {common['persistence_slope']:+.3f} {interval(common['persistence_ci'])} "
            f"| {common['model_minus_persistence']:+.3f} {interval(common['model_minus_persistence_ci'])} "
            f"| {pairs} |"
        )


if __name__ == "__main__":
    main()
