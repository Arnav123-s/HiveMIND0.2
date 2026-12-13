#!/usr/bin/env bash
# One CPU entry point. All state is local to the supplied build root.
set -euo pipefail
umask 077
if [[ $# != 1 || $1 != /* ]]; then
    echo 'Usage: bash k28_data/run.sh /absolute/dedicated/build-root' >&2
    exit 2
fi
cd "$(dirname "$0")/.."
root="$1"
mkdir -p "$root/cache"
for req in git g++ python3.12; do command -v "$req" > /dev/null; done
if ! command -v 7zz >/dev/null && ! command -v 7z >/dev/null; then
    echo 'Install 7zip for the archived full-history fallback and its round-trip test.' >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTHONUTF8=1
export K28_MODEL_CACHE="$root/cache/model"
if [[ ! -x "$root/venv/bin/python" ]]; then
    python3.12 -m venv "$root/venv"
fi
py="$root/venv/bin/python"
"$py" -m pip install --disable-pip-version-check --only-binary=:all: -r k28_data/requirements-semantic.txt
"$py" -c 'from pathlib import Path; from k28_data.semantic import model; import os; model(Path(os.environ["K28_MODEL_CACHE"]))'
round=$(mktemp -d "$root/attempt.XXXXXXXX")
echo "Evidence in $round"
for i in 1 2; do
    "$py" -m unittest discover -s k28_data -t . -v 2>&1 | tee "$round/tests-$i.log"
    "$py" -m k28_data preflight "$round/preflight-$i.json"
done
cmp "$round/preflight-1.json" "$round/preflight-2.json"
"$py" -m k28_data build "$round/packet" --cache "$root/cache"
"$py" -m k28_data verify "$round/packet"
