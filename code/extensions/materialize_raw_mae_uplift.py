"""Materialize raw MAE / delta / uplift evidence from verified artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts"
OUTPUT = ROOT / "artifacts" / "extensions" / "raw_mae_uplift.csv"


def main() -> None:
    paths = sorted(SOURCE.glob("fixed_target_*.json"))
    paths = [path for path in paths if path.name != "fixed_target_estimand_summary.json"]
    rows = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        # Filename convention: fixed_target_<dataset>_<model>.json; both
        # dataset names contain an underscore, so split from the right.
        dataset, model = path.stem.removeprefix("fixed_target_").rsplit("_", 1)
        for alternative, contrast in sorted(payload["contrasts"].items()):
            for context_text, summary in sorted(
                contrast["by_context"].items(), key=lambda item: int(item[0])
            ):
                records = summary["paired_records"]
                mean_observed = sum(float(row["observed_error"]) for row in records) / len(records)
                mean_alternative = sum(float(row["alternative_error"]) for row in records) / len(records)
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "alternative": alternative,
                        "context_nodes": int(context_text),
                        "n_paired_records": len(records),
                        "mean_observed_mae_mph": mean_observed,
                        "mean_alternative_mae_mph": mean_alternative,
                        "mean_raw_error_difference_mph": float(summary["mean_raw_error_difference"]),
                        "mean_uplift_pct": 100.0 * float(summary["mean_uplift"]),
                        "uplift_ci_low_pct": 100.0 * float(summary["ci_low"]),
                        "uplift_ci_high_pct": 100.0 * float(summary["ci_high"]),
                        "positive_pair_pct": 100.0 * float(summary["positive_pair_fraction"]),
                        "source_artifact": path.name,
                    }
                )

    fieldnames = list(rows[0])
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUTPUT}")


if __name__ == "__main__":
    main()
