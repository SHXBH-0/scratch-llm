#!/usr/bin/env bash
set -e

echo "=== RUNNING DOMAIN LLM AGENT SMOKE TESTS ==="
./venv/bin/python -m pytest tests/unit/ tests/integration/ tests/safety/ -v
echo "=== ALL SMOKE TESTS PASSED SUCCESSFULLY ==="
