#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
sha256sum --check SHA256SUMS
work=$(mktemp -d)
echo "$work"
OUTPUT="$work/new" python measure.py test_rebuild.py
