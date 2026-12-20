#!/bin/sh
set -eu
exec python3 "$(dirname "$0")/gpu_fifo.py" "$@"
