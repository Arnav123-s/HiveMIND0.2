#!/bin/sh
set -eu
cd "$(dirname "$0")"
bin=$(mktemp)
trap 'rm -f "$bin"' EXIT HUP INT TERM
gcc -O3 -Wall -Wextra -std=c11 bench.c -lm -o "$bin"
"$bin"
