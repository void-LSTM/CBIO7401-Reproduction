"""Figures for the report (reads results/summary.json and results/e3_summary.json).

Usage: python -m experiments.figures
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "report", "figures")

# Categorical slots in fixed order (paper, ours, MCL, CausalVAE, BetaVAE, ours without eta)
C = {"paper": "#257de0", "ours": "#f47230", "mcl": "#00b894", "causalvae": "#f2a600",
     "betavae": "#ee7fac", "noeta": "#6a4ce2"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def g(d, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k)
    return d


def bar(ax, x, s, color, w, label=None, value=False):
    if s is None:
        return
    m, sd = s["mean"], s["sd"]
    ax.bar(x, m, w * 0.92, color=color, label=label, zorder=2)
    ax.errorbar(x, m, yerr=sd, color=INK, lw=0.8, capsize=1.5, zorder=3)
    if value:
        ax.text(x, m + sd + 0.02, f"{m:.2f}", ha="center", va="bottom", fontsize=6, color=INK)


def fig_main(S):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    groups = ["case1", "case2", "case3", "mnist"]
    labels = ["Case 1", "Case 2", "Case 3", "Variant MNIST"]
    series = ["paper", "ours", "mcl", "causalvae", "betavae"]
    names = {"paper": "Paper (reported)", "ours": "Ours, $\\hat z$ only", "mcl": "MCL",
             "causalvae": "CausalVAE", "betavae": "BetaVAE"}
    w = 0.16
    for gi, grp in enumerate(groups):
        for si, s in enumerate(series):
            x = gi + (si - 2) * w
            if s == "paper":
                v = S["paper"]["e2_mcc"]["ours"] if grp == "mnist" else S["paper"]["e1"][grp]["ours"]
                ax.bar(x, v, w * 0.92, color=C[s], label=names[s] if gi == 0 else None, zorder=2)
                continue
            if grp == "mnist":
                st = g(S, "e2", s, "mcc_z" if s == "ours" else "mcc_all")
            else:
                st = g(S, "e1", f"{grp}|{s}", "mcc_z" if s == "ours" else "mcc_all")
            bar(ax, x, st, C[s], w, names[s] if gi == 0 else None)
        fl = g(S, "e2", "ours", "mcc_floor_true") if grp == "mnist" else g(S, "e1", f"{grp}|ours", "mcc_floor_true")
        if fl:
            ax.hlines(fl["mean"], gi - 2.6 * w, gi + 2.6 * w, colors=INK, linestyles=(0, (2, 1.5)), lw=0.9, zorder=4,
                      label="Rotation floor" if gi == 0 else None)
    ax.set_xticks(range(len(groups)), labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("MCC (higher is better)")
    ax.set_title("(a) Latent recovery", loc="left", fontsize=8.5, color=INK)
    ax.legend(ncol=3, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    xs = [0.0, 0.25, 0.5, 0.75]
    ax.plot([100 * x for x in xs], [S["paper"]["ablation"][str(x)] if str(x) in S["paper"]["ablation"]
                                    else S["paper"]["ablation"][x] for x in xs],
            "-o", color=C["paper"], lw=2, ms=4, label="Paper (reported)")
    for key, col, lab in (("default|ours", C["ours"], "Ours"), ("no_eta|ours", C["noeta"], "Ours, data without $\\eta$")):
        ms = [g(S, "ablation", f"{key}|{x}", "mcc_z") for x in xs]
        if not all(ms):
            continue
        m = np.array([v["mean"] for v in ms])
        sd = np.array([v["sd"] for v in ms])
        X = [100 * x for x in xs]
        ax.fill_between(X, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.plot(X, m, "-o", color=col, lw=2, ms=4, label=lab)
    fl = [g(S, "ablation", f"default|ours|{x}", "mcc_floor_true") for x in xs]
    if all(fl):
        ax.plot([100 * x for x in xs], [v["mean"] for v in fl], color=INK, ls=(0, (2, 1.5)), lw=0.9,
                label="Rotation floor")
    ax.axvspan(45, 55, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.text(50, 1.065, "Cond. 4.3 holds", ha="center", va="top", fontsize=6, color=INK2)
    ax.set_xticks([0, 25, 50, 75], ["0%", "25%", "50%", "75%"])
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("Cross-modal sparsity ratio (Case 1)")
    ax.set_title("(b) Sparsity ablation", loc="left", fontsize=8.5, color=INK)
    ax.legend(fontsize=6.3, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_main.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_main.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_e4(S):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2))
    sel = S.get("e4_selection", {})
    for k, (case, true_d, col) in enumerate((("case1", 2, C["ours"]), ("case2", 3, C["paper"]))):
        ds = sorted({int(key.split("|")[1]) for key in S["e4"] if key.startswith(case)})
        mc = [S["e4"][f"{case}|{d}"]["mcc_z"] for d in ds]
        rot = [S["e4"][f"{case}|{d}"]["mcc_rot_est"]["mean"] for d in ds]
        lab = f"{'Case 1' if case == 'case1' else 'Case 2'} (true: {true_d})"
        axes[0].errorbar(ds, [v["mean"] for v in mc], yerr=[v["sd"] for v in mc], color=col, lw=2, marker="o",
                         ms=4, capsize=2, label=lab)
        axes[0].plot(ds, rot, color=col, lw=1, ls=(0, (2, 1.5)))
        axes[0].axvline(true_d, color=col, lw=0.8, ls=":")
        chosen = sel.get(case, {}).get("chosen", [])
        counts = [chosen.count(d) for d in range(1, 6)]
        axes[1].bar(np.arange(1, 6) + (k - 0.5) * 0.36, counts, 0.34, color=col, label=lab, zorder=2)
    axes[0].set_ylabel("MCC (dashed: own-subspace floor)")
    axes[0].set_xlabel("Latents per modality in the model")
    axes[1].set_ylabel("Seeds (of 5)")
    axes[1].set_xlabel("Latent count with the lowest validation loss")
    axes[0].set_title("(a) Latent recovery vs. latent count", loc="left", fontsize=8.5)
    axes[1].set_title("(b) Count chosen by validation loss", loc="left", fontsize=8.5)
    axes[0].legend(fontsize=6.5, loc="lower right")
    axes[1].legend(fontsize=6.5, loc="upper right")
    axes[1].set_ylim(0, 5.5)
    axes[1].grid(axis="x", visible=False)
    for a in axes:
        a.set_xticks([1, 2, 3, 4, 5])
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_e4.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_e4.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_e3(E, E_long=None):
    runs = E["runs"]
    key = lambda r: f"{r['order']}|{r['control']}|sp{r['sp_mult']}"  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1.25, 0.8, 1.15]})
    # (a) mean edge probability during training
    ax = axes[0]
    series = [("rna_first|none|sp1.0", "Paper weights", C["ours"]),
              ("rna_first|shuffled|sp1.0", "Shuffled proteins", C["betavae"]),
              ("rna_first|none|sp0.1", "Penalty ×0.1", C["mcl"]),
              ("rna_first|none|sp10.0", "Penalty ×10", C["paper"])]
    for k, lab, col in series:
        curves = [r["p_mean_curve"] for r in runs if key(r) == k and r.get("p_mean_curve")]
        if not curves:
            continue
        n = min(map(len, curves))
        m = np.mean([c[:n] for c in curves], 0)
        ax.plot(np.arange(1, n + 1), m, color=col, lw=2)
        ax.text(n + 3, m[-1], lab, color=INK, fontsize=6.5, va="center")
    ax.axvline(20, color=INK2, lw=0.8, ls=(0, (2, 1.5)))
    ax.axvline(100, color=INK2, lw=0.8, ls=(0, (2, 1.5)))
    ax.set_xlim(0, 175)
    ax.set_xticks([0, 20, 100], ["0", "20\nwarm-up\nends", "100\nstopping\nallowed"], fontsize=6.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean edge probability")
    ax.set_title("(a) Edge gates during training", loc="left", fontsize=8.5)
    # (b) AUROC of marker correspondence for edges vs non-edges
    ax = axes[1]
    groups = [([r for r in runs if key(r) == "rna_first|none|sp1.0"], "RNA\nfirst", C["ours"]),
              ([r for r in runs if key(r) == "prot_first|none|sp1.0"], "Protein\nfirst", C["paper"])]
    if E_long:
        groups.append(([r for r in E_long["runs"]], "RNA first,\n200 ep.", C["noeta"]))
    for i, (rs, lab, col) in enumerate(groups):
        vals = [r["auroc_corr"] for r in rs if r["auroc_corr"] == r["auroc_corr"]]
        if not vals:
            continue
        ax.bar(i, np.mean(vals), 0.6, color=col, zorder=2)
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.13, 0.13, len(vals)), vals, s=8, color=INK, zorder=3)
    ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (2, 1.5)))
    ax.text(-0.45, 0.52, "chance", fontsize=6, color=INK2, ha="left", va="bottom")
    ax.set_xticks(range(len(groups)), [g[1] for g in groups], fontsize=6.5)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("AUROC (marker match → edge)")
    ax.set_title("(b) Edges follow markers", loc="left", fontsize=8.5)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    # (c) one learned cross-modal adjacency
    ax = axes[2]
    r0 = sorted([r for r in runs if key(r) == "rna_first|none|sp1.0"], key=lambda r: r["seed"])
    if r0:
        r0 = r0[0]
        A = np.array(r0["cross_adjacency"])
        ax.imshow(A, cmap="Greys", vmin=0, vmax=1.4, aspect="auto")
        ax.set_yticks(range(A.shape[0]), r0["top_gene_per_rna_latent"], fontsize=5.5)
        ax.set_xticks(range(A.shape[1]), r0["top_prot_per_prot_latent"], fontsize=5.5, rotation=90)
        ax.set_ylabel("RNA latent (top gene)")
        ax.set_xlabel("Protein latent (top protein)")
        ax.grid(False)
        ax.set_title(f"(c) RNA→protein edges, seed {r0['seed']}", loc="left", fontsize=8.5)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(FIG, "fig_e3.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig_e3.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    S = json.load(open(os.path.join(ROOT, "results", "summary.json")))
    fig_main(S)
    if S.get("e4"):
        fig_e4(S)
    p = os.path.join(ROOT, "results", "e3_summary.json")
    pl = os.path.join(ROOT, "results", "e3_long_summary.json")
    if os.path.exists(p):
        fig_e3(json.load(open(p)), json.load(open(pl)) if os.path.exists(pl) else None)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
