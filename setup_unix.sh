#!/bin/sh
# Use PYTHON=/path/to/python to select an interpreter. Paths may contain spaces.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -n "${PYTHON:-}" ]; then
    exec "$PYTHON" "$root/bench/cpu/setup_laptop.py" "$@"
fi
for python in python3.12 python3.13 python3; do
    if command -v "$python" >/dev/null 2>&1; then
        exec "$python" "$root/bench/cpu/setup_laptop.py" "$@"
    fi
done
echo "Install 64-bit Python 3.12 or 3.13 with venv." >&2
exit 1
