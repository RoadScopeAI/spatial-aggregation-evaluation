#!/bin/bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CODE="$ROOT/code/extensions"

bash "$CODE/run_common_timestamp_experiment.sh" full
for phase in permutation-smoke adaptive-smoke permutation-full adaptive-full; do
  echo "phase start: $phase"
  bash "$CODE/run_extension_cells.sh" "$phase"
  echo "phase complete: $phase"
done
echo "all robustness extensions complete"
