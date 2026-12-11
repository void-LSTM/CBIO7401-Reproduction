#!/bin/bash
#SBATCH -J mmcrl-pack
#SBATCH -p cscc-gpu-p
#SBATCH -q cscc-gpu-qos
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH -o logs/%x-%j.out
# Runs every line of a command file in parallel on one GPU node and waits.
# Usage: sbatch slurm/pack.sbatch <command-file>
CMDS=$1
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
i=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  echo "[pack] $line"
  bash -c "$line" > "logs/pack-${SLURM_JOB_ID}-$i.log" 2>&1 &
  i=$((i+1))
done < "$CMDS"
wait
echo "[pack] all done"
