import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parent
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

for path in (CODE, CODE / "extensions"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

python_paths = [str(CODE), str(CODE / "extensions")]
if os.environ.get("PYTHONPATH"):
    python_paths.append(os.environ["PYTHONPATH"])
os.environ["PYTHONPATH"] = os.pathsep.join(python_paths)
