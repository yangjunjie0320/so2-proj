#!/bin/bash
# Run partition.py for each argument line, one after another: run.sh THREADS "NAME METHOD BASIS [FINE]" ...
cd "$(dirname "$0")" || exit 1
export PYTHONPATH="$(cd ../../.. && pwd)" OMP_NUM_THREADS=$1
shift
mkdir -p logs
for a in "$@"; do
  ../../../.venv/bin/python -u partition.py $a > "logs/${a// /-}.log" 2>&1 || echo "FAIL $a"
done
