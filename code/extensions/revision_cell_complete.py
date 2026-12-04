"""Exit successfully only for a schema-complete primary revision cell."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_manifest import result_key, validate_primary_result


def is_complete(result_path: Path, audit_path: Path, history_path: Path) -> bool:
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
        result_key(result)
        validate_primary_result(result)
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if audit.get("support_id") != f"k{int(result['support_count'])}":
            return False
        if int(history.get("best_epoch", -1)) != int(result["best_epoch"]):
            return False
        if int(history.get("stopped_epoch", -1)) != int(result["stopped_epoch"]):
            return False
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("history", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if is_complete(args.result, args.audit, args.history) else 1)


if __name__ == "__main__":
    main()
