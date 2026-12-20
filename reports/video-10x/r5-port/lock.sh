#!/bin/sh
set -eu
exec "$R5_PYTHON" "$(dirname "$0")/queue.py" "$@"
