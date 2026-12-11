#!/bin/bash
#SBATCH -J mmcrl-e2
#SBATCH -p cscc-gpu-p
#SBATCH -q cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
# Usage: sbatch slurm/e2_mnist.sbatch <seed>
SEED=${1:-0}
PY=${PY:-$HOME/miniconda3/envs/mmcrl/bin/python}
cd "$SLURM_SUBMIT_DIR"
$PY -m experiments.mnist --data-root data/torchvision --cache data/cache \
    --out results/e2_seed${SEED}.jsonl --seeds ${SEED} \
    --methods ours,ours_synw,betavae,causalvae,mcl
