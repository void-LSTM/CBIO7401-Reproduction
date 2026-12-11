# Reproducing multimodal causal representation learning

Independent reimplementation and reproducibility study of

> Sun et al., *Causal Representation Learning from Multimodal Biomedical Observations*, ICLR 2025 ([arXiv:2411.06518](https://arxiv.org/abs/2411.06518)).

CBIO7401 course project (MBZUAI, Fall 2026). The final report is in [`report/main.pdf`](report/main.pdf).

The paper claims that sparse causal links *between* modalities make each latent variable identifiable. No official code exists; everything here was rebuilt from the paper and its appendix, and every unspecified detail is listed in Table 1 of the report.

## Layout

```
mmcrl/                 library
  graphs.py            latent graphs, numerical check of Condition 4.3, SHD
  data_synthetic.py    simulation cases 1-3 and the sparsity ablation
  data_mnist.py        variant MNIST (coloured MNIST + Fashion-MNIST)
  data_citeseq.py      bone-marrow CITE-seq preprocessing (GEO GSE194122)
  model.py             per-modality VAEs + latent SCM prior (conditional flow, gated adjacency)
  baselines.py         BetaVAE, unsupervised CausalVAE, multimodal contrastive learning (MCL)
  metrics.py           MCC, R^2, graph metrics, rotation floor
  train.py             training loop (Adam, StepLR, sparsity warm-up, early stopping)
experiments/
  sim.py               E1, sparsity ablation, diagnostics, E4 (grids, parallel runner)
  mnist.py             E2
  citeseq.py           E3 (both causal orders + shuffled control + sparsity path)
  citeseq_analysis.py  E3 analysis (marker correspondence, direction, stability)
  summarize.py         aggregates results/*.jsonl -> results/summary.json, report tables
  figures.py           report figures
slurm/                 batch scripts used on the GPU cluster
results/               raw per-run results (JSON lines) and summaries
report/                LaTeX source and PDF of the final report
```

## Setup

```bash
conda create -n mmcrl -c conda-forge python=3.12 pytorch torchvision numpy scipy scikit-learn pandas matplotlib anndata
conda activate mmcrl
```

## Reproducing the results

Simulations (CPU; about 2 hours on 12 cores for all grids):

```bash
python -m experiments.sim --grid e1       --out results/e1.jsonl       --workers 12
python -m experiments.sim --grid ablation --out results/ablation.jsonl --workers 12
python -m experiments.sim --grid diag     --out results/diag.jsonl     --workers 12
python -m experiments.sim --grid e4       --out results/e4.jsonl       --workers 12
```

Variant MNIST (GPU; MNIST and Fashion-MNIST are downloaded by torchvision):

```bash
for s in 0 1 2 3 4; do
  python -m experiments.mnist --seeds $s --out results/e2_seed$s.jsonl \
      --methods ours,ours_synw,betavae,causalvae,mcl
done
```

CITE-seq (download `GSE194122_openproblems_neurips2021_cite_BMMC_processed.h5ad.gz` from GEO and unzip into `data/citeseq/`):

```bash
python -m experiments.citeseq --h5ad data/citeseq/GSE194122_cite_BMMC_processed.h5ad \
    --cache data/citeseq/processed_site1.npz --batches s1d1,s1d2,s1d3 --out results/e3/main --grid all
python -m experiments.citeseq_analysis results/e3 > results/e3_summary.json
```

Tables and figures:

```bash
python -m experiments.summarize
python -m experiments.figures
cd report && tectonic main.tex
```

Each run is identified by its configuration; re-running a grid skips configurations that already have a result.

## Main findings

See the report for numbers. In short:

* Our model recovers the simulated latents only partly (MCC 0.70-0.76 against the paper's 0.84-0.91), and the MCL baseline scores higher.
* MCC has a high floor: a representation that recovers only each modality's latent subspace, in a random basis, already scores 0.76-0.83 on the paper's cases.
* Without modality-specific variables in the data our model clearly beats that floor (MCC 0.93 vs 0.83 in Case 1), so the gap comes from separating shared from modality-specific information, not from the sparsity step.
* Only some of the paper's sparsity levels satisfy its own Condition 4.3, and with three latents per modality no graph at the paper's 50% level does.
* The effective sparsity penalty depends on how the loss is reduced over samples, which the paper does not say; under two of three natural readings the learned graph collapses.
