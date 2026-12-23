#!/usr/bin/env bash
set -e

echo "=== RUNNING FROZEN BENCHMARK EVALUATION (M0 to M4) ==="
./venv/bin/python src/eval/evaluate_systems.py
echo "=== EVALUATION AND BENCHMARKING COMPLETE ==="
