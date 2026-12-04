#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CODE="$ROOT/code/extensions"

for phase in graphfree-smoke graphfree-full; do
  echo "phase start: $phase"
  bash "$CODE/run_extension_cells.sh" "$phase"
  echo "phase complete: $phase"
done
echo "graph-free context-aware experiment complete"
