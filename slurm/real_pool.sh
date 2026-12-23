#!/bin/bash
# Norman screen: all models, folds and seeds.  usage: sbatch slurm/real_pool.sh [WORKERS_PER_GPU] [STEPS]
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/realpool_%j.out
WPG=${1:-8}; STEPS=${2:-2000}
PY=${PYTHON:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe_$SLURM_JOB_ID; export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log_$SLURM_JOB_ID
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
nvidia-cuda-mps-control -d && echo MPS_STARTED
sleep 2
NW=$((4*WPG))
for w in $(seq 0 $((NW-1))); do
  CUDA_VISIBLE_DEVICES=$((w % 4)) $PY -m gjwm.real --worker $w --nworkers $NW --data data/norman/norman_prep.npz --out results/R_norman --steps $STEPS > logs/rw_${SLURM_JOB_ID}_$w.log 2>&1 &
done
wait
echo quit | nvidia-cuda-mps-control
echo ALLDONE
