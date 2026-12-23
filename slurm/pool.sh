#!/bin/bash
# Run one or more registered experiments on a single 4-GPU node.
# usage: sbatch [--partition=...] slurm/pool.sh EXPLIST [WORKERS_PER_GPU] [EXTRA_ARGS]
#   EXPLIST: comma-separated experiment names from gjwm/run.py (e.g. E13_base,E14_real)
# Runs are small, so many workers share each GPU through CUDA MPS. Finished runs are skipped,
# so the script can be resubmitted after an interruption.
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=120
#SBATCH --mem=800G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/pool_%j.out
EXPS=$1; WPG=${2:-20}; EXTRA=$3
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PYTHON:-python}
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID; export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && echo MPS_STARTED
sleep 2
NG=4; NW=$((NG*WPG))
echo "exps=$EXPS workers=$NW host=$(hostname)"
for w in $(seq 0 $((NW-1))); do
  CUDA_VISIBLE_DEVICES=$((w % NG)) $PY -m gjwm.run --exp $EXPS --worker $w --nworkers $NW --out results $EXTRA > logs/w_${SLURM_JOB_ID}_$w.log 2>&1 &
done
wait
echo quit | nvidia-cuda-mps-control
echo ALLDONE
