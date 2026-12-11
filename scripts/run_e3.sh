#!/usr/bin/env bash
# E3 as run for the report: five groups in parallel on one CPU machine (2 threads each).
set -euo pipefail
cd "$(dirname "$0")/.."
H5=data/citeseq/GSE194122_cite_BMMC_processed.h5ad
CACHE=data/citeseq/processed_site1.npz
mkdir -p logs/e3
for spec in "mainA main 0,1" "mainB main 2,3" "mainC main 4" "pathA path 0" "pathB path 1,2"; do
  set -- $spec
  OMP_NUM_THREADS=2 python -m experiments.citeseq --h5ad "$H5" --cache "$CACHE" --batches s1d1,s1d2,s1d3 \
      --out "results/e3/$1" --grid "$2" --seeds "$3" --threads 2 > "logs/e3/$1.log" 2>&1 &
done
wait
python -m experiments.citeseq_analysis results/e3 > results/e3_summary.json
