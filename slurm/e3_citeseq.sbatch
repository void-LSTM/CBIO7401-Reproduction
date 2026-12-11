#!/bin/bash
#SBATCH -J mmcrl-e3
#SBATCH -p cscc-gpu-p
#SBATCH -q cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
# Usage: sbatch slurm/e3_citeseq.sbatch <grid: main|path> <seeds, e.g. 0,1> <out-subdir>
GRID=${1:-main}; SEEDS=${2:-0,1,2,3,4}; SUB=${3:-main}
PY=${PY:-$HOME/miniconda3/envs/mmcrl/bin/python}
cd "$SLURM_SUBMIT_DIR"
$PY -m experiments.citeseq --h5ad data/citeseq/GSE194122_cite_BMMC_processed.h5ad \
    --cache data/citeseq/processed_site1.npz --out results/e3/${SUB} --grid ${GRID} --seeds ${SEEDS}
