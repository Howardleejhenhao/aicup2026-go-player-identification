# Common environment of every script (source it).  One root for all data: AICUP_GO_ROOT (default <repo>/workdir).
#   REPO           this repository (code only; nothing is written here)
#   AICUP_GO_ROOT  data, caches, models and outputs (layout: configs/paths.json)
#   PY             Python interpreter of the environment of requirements.txt (default python3)
#   NPROC          processes of the multiprocessing steps (default: all cores)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; export REPO
export AICUP_GO_ROOT="${AICUP_GO_ROOT:-$REPO/workdir}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
PY="${PY:-python3}"; export PY
export NPROC="${NPROC:-$(nproc)}"
mkdir -p "$AICUP_GO_ROOT"
log() { echo "$(date -u +%H:%M:%S) $*"; }
# cfg FILE EXPR : evaluate a Python expression on configs/FILE (parsed JSON as d); lists are printed space-separated
cfg() { "$PY" -I -c "import json,sys; d=json.load(open(sys.argv[1])); r=eval(sys.argv[2]); print(' '.join(map(str, r)) if isinstance(r, (list, tuple)) else r)" "$REPO/configs/$1" "$2"; }
# real_dir DIR : create DIR and refuse to continue if it (or a parent below AICUP_GO_ROOT) is a symlink (outputs must not land in linked inputs)
real_dir() { local d="$1" p; mkdir -p "$d"; p="$d"; while [ "$p" != "$AICUP_GO_ROOT" ] && [ "$p" != / ] && [ "$p" != . ]; do
  [ -L "$p" ] && { echo "refusing to write into a symlinked directory: $p"; exit 1; }; p=$(dirname "$p"); done; }
