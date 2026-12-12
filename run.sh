#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MKL_THREADING_LAYER=GNU
mkdir -p results
python -m unittest -v test_sampling 2>&1 | tee results/tests.txt
python analyze.py
python -u -c 'from pathlib import Path; from benchmark import measure_decode; measure_decode(Path("results"))'
python -u benchmark.py demo_run/demo_vfr.mp4 --samples 8 --out-dir results
