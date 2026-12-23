#!/bin/bash
# Run one experiment on a single machine with N parallel worker processes (default 4).
# usage: bash scripts/run_local.sh EXPERIMENT [N]
EXP=$1; N=${2:-4}; PY=${PYTHON:-python}
mkdir -p logs
for w in $(seq 0 $((N-1))); do
  $PY -m gjwm.run --exp $EXP --worker $w --nworkers $N --out results > logs/local_${EXP}_$w.log 2>&1 &
done
wait
