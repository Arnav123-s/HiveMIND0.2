#!/bin/sh
set -eu
cd "$(dirname "$0")"
bin=$(mktemp)
trap 'rm -f "$bin"' EXIT HUP INT TERM
gcc -O3 -ffp-contract=off -Wall -Wextra -std=c11 bench_update.c -lm -o "$bin"
"$bin"
