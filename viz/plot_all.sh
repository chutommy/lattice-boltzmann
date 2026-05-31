#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-python3}

for script in plot_*.py; do
    "$PYTHON" "$script"
done
