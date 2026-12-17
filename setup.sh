#!/bin/sh
# Install local dependencies and run checks. Persistent service installation is opt-in.
set -e
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
[ -d .venv ] || "$PYTHON" -m venv .venv
PY=.venv/bin/python
$PY -c "import torch" 2>/dev/null || $PY -m pip install torch --index-url https://download.pytorch.org/whl/cpu
$PY -m pip install -q -r requirements.txt
$PY -c "import llama_cpp" 2>/dev/null || CMAKE_ARGS="-DGGML_NATIVE=ON" $PY -m pip install llama-cpp-python==0.3.36
$PY -m playwright install chromium
$PY training/cells_build.py
$PY -m pytest -q tests
if [ "${HIVE_INSTALL_SERVICE:-0}" = "1" ] && [ "${HIVE_NO_SERVICE:-0}" != "1" ]; then
    $PY -m team install
    echo "setup: the always-on agent is installed. Talk to the hive with ./hive ; its log is memory/serve.log"
fi
