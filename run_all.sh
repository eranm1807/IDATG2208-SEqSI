#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python run_experiments.py --groups all --out results --data ./data
python analysis.py --runs results/runs --out results
python extra_tests.py --runs results/runs
