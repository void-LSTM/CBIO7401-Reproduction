"""Aggregate all result files into results/summary.json and LaTeX tables.

Usage: python -m experiments.summarize
"""
from __future__ import annotations

import collections
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "report", "tables")

# Values reported by Sun et al. (2025). E1 and the ablation are read off bar/line
# charts (approximate); E2 is from their Table 2.
PAPER = {
    "e1": {"case1": {"ours": 0.84, "causalvae": 0.48, "mcl": 0.26, "betavae": 0.02},
           "case2": {"ours": 0.86, "causalvae": 0.54, "mcl": 0.42, "betavae": 0.03},
           "case3": {"ours": 0.91, "causalvae": 0.68, "mcl": None, "betavae": 0.05}},
    "ablation": {0.0: 0.62, 0.25: 0.68, 0.5: 0.80, 0.75: 0.86},
    "e2_mcc": {"ours": 0.85, "causalvae": 0.74, "mcl": 0.63, "betavae": 0.53},
    "e2_r2": {"ours": 0.90, "causalvae": 0.50, "mcl": 0.79, "betavae": 0.68},
}


def load(path):
    out = []
    for p in sorted(glob.glob(path)):
        for line in open(p):
            r = json.loads(line)
            if "error" in r or "skipped" in r:
                continue
            out.append(r)
    return out


def ms(vals):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "sd": float(np.std(vals)), "n": len(vals)}


def group(rows, keyf, metrics):
    g = collections.defaultdict(list)
    for r in rows:
        g[keyf(r)].append(r)
    return {k: {m: ms([r.get(m) for r in rs]) for m in metrics} for k, rs in g.items()}


SIM_METRICS = ["mcc_z", "mcc_z_spearman", "mcc_all", "r2_z", "r2_all", "mcc_rot_est", "mcc_floor_true",
               "shd_cross", "n_edges_cross_est", "n_edges_cross_true", "sparsity_realised"]


def fmt(s, nd=2):
    if s is None:
        return "--"
    return f"{s['mean']:.{nd}f} $\\pm$ {s['sd']:.{nd}f}"


def main():
    os.makedirs(TAB, exist_ok=True)
    summary = {"paper": PAPER}
    e1 = load(os.path.join(RES, "e1.jsonl"))
    summary["e1"] = {f"{k[0]}|{k[1]}": v for k, v in
                     group(e1, lambda r: (r["cfg"]["case"], r["cfg"]["method"]), SIM_METRICS).items()}
    summary["e1_condition43"] = {c: [r["condition_43"] for r in e1 if r["cfg"]["case"] == c and r["cfg"]["method"] == "ours"]
                                 for c in ("case1", "case2", "case3")}
    ab = load(os.path.join(RES, "ablation.jsonl"))
    summary["ablation"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in
                           group(ab, lambda r: (r["cfg"].get("variant", "default"), r["cfg"]["method"],
                                                r["cfg"]["sparsity"]), SIM_METRICS + ["condition_43"]).items()}
    dg = load(os.path.join(RES, "diag.jsonl"))
    summary["diag"] = {f"{k[0]}|{k[1]}": v for k, v in
                       group(dg, lambda r: (r["cfg"]["variant"], r["cfg"]["case"]), SIM_METRICS).items()}
    pa = load(os.path.join(RES, "path.jsonl"))
    for r in pa:
        r["shd0"] = float(r.get("shd_cross") == 0)
        # cross-modal edges only point from modality 1 to 2 (fixed order), so
        # SHD = false positives + false negatives and the true positives follow
        r["tp_cross"] = (r["n_edges_cross_est"] + r["n_edges_cross_true"] - r["shd_cross"]) / 2
    summary["path"] = group(pa, lambda r: r["cfg"]["a_sp"], SIM_METRICS + ["shd0", "tp_cross", "n_edges_all_est"])
    e4 = load(os.path.join(RES, "e4.jsonl"))
    for r in e4:
        r["val"] = r["hist"]["best_val"]
    summary["e4"] = {f"{k[0]}|{k[1]}": v for k, v in
                     group(e4, lambda r: (r["cfg"]["case"], r["cfg"]["dz_model"]), SIM_METRICS + ["val"]).items()}
    # how often validation loss picks the true latent count (per case and seed)
    pick = {}
    for case, true_d in (("case1", 2), ("case2", 3)):
        rows = [r for r in e4 if r["cfg"]["case"] == case]
        seeds = sorted({r["cfg"]["seed"] for r in rows})
        chosen = []
        for s in seeds:
            rs = [r for r in rows if r["cfg"]["seed"] == s]
            chosen.append(int(min(rs, key=lambda r: r["val"])["cfg"]["dz_model"]))
        pick[case] = {"true": true_d, "chosen": chosen}
    summary["e4_selection"] = pick
    e2 = load(os.path.join(RES, "e2_seed*.jsonl")) + load(os.path.join(RES, "e2diag_seed*.jsonl"))
    summary["e2"] = group(e2, lambda r: r["tag"], ["mcc_z", "r2_z", "mcc_all", "r2_all", "mcc_pos_z", "r2_pos_z",
                                                   "mcc_pos_all", "r2_pos_all", "mcc_rot_est", "mcc_floor_true",
                                                   "shd_cross", "n_edges_cross_est"])
    e3p = os.path.join(RES, "e3_summary.json")
    if os.path.exists(e3p):
        summary["e3"] = json.load(open(e3p))["summary"]
    e3l = os.path.join(RES, "e3_long_summary.json")
    if os.path.exists(e3l):
        summary["e3_long"] = json.load(open(e3l))["summary"]
    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    write_tables(summary)
    print("wrote results/summary.json and report/tables/*.tex")


def write_tables(S):
    e1 = S["e1"]
    P = S["paper"]
    rows = []
    for case, lab in (("case1", "E1 Case 1"), ("case2", "E1 Case 2"), ("case3", "E1 Case 3")):
        g = lambda m, k="mcc_all": e1.get(f"{case}|{m}", {}).get(k)  # noqa: E731
        pv = lambda m: f"\\pv{{{P['e1'][case][m]:.2f}}}" if P["e1"][case][m] is not None else ""  # noqa: E731
        floor = g("ours", "mcc_floor_true")
        rows.append(f"{lab} & {fmt(g('ours', 'mcc_z'))} {pv('ours')} & {fmt(g('ours'))} & "
                    f"{fmt(g('causalvae'))} {pv('causalvae')} & "
                    f"{fmt(g('mcl')) if g('mcl') else 'n/a'} {pv('mcl')} & {fmt(g('betavae'))} {pv('betavae')} & "
                    f"{floor['mean']:.2f} \\\\")
    e2 = S.get("e2", {})
    if e2:
        for metric, lab, pk in (("mcc", "E2 MNIST, MCC", "e2_mcc"), ("r2", "E2 MNIST, $R^2$", "e2_r2")):
            g = lambda t, k: e2.get(t, {}).get(k)  # noqa: E731
            pv = lambda m: f"\\pv{{{P[pk][m]:.2f}}}"  # noqa: E731
            floor = g("ours", "mcc_floor_true") if metric == "mcc" else None
            rows.append(f"{lab} & {fmt(g('ours', metric + '_z'))} {pv('ours')} & {fmt(g('ours', metric + '_all'))} & "
                        f"{fmt(g('causalvae', metric + '_all'))} {pv('causalvae')} & "
                        f"{fmt(g('mcl', metric + '_all'))} {pv('mcl')} & {fmt(g('betavae', metric + '_all'))} {pv('betavae')} & "
                        f"{floor['mean']:.2f} \\\\" if floor else
                        f"{lab} & {fmt(g('ours', metric + '_z'))} {pv('ours')} & {fmt(g('ours', metric + '_all'))} & "
                        f"{fmt(g('causalvae', metric + '_all'))} {pv('causalvae')} & "
                        f"{fmt(g('mcl', metric + '_all'))} {pv('mcl')} & {fmt(g('betavae', metric + '_all'))} {pv('betavae')} & -- \\\\")
    with open(os.path.join(TAB, "main.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")
    # diagnostics
    names = [("default", "Default (paper weights, 3 restarts)"),
             ("fixed_true_graph", "$\\hat A$ fixed to the true graph"),
             ("sparsity_cross_only", "$L_1$ on cross-modal entries only"),
             ("no_sparsity", "No sparsity term ($\\alpha_{\\mathrm{Sp}}=0$)"),
             ("reduction_sum", "Minibatch-sum reduction"),
             ("reduction_mean", "Per-sample mean reduction"),
             ("kl_weight_0.1", "$\\alpha_{\\mathrm{Ind}} = 0.1$"),
             ("laplace_noise", "Laplace instead of Gaussian noise"),
             ("single_restart", "Single restart"),
             ("no_eta_data", "Data without modality-specific $\\eta$"),
             ("no_eta_no_sparsity", "\\quad and no sparsity term"),
             ("no_eta_fixed_true_graph", "\\quad and $\\hat A$ fixed to the true graph")]
    rows = []
    for key, lab in names:
        cells = []
        for case in ("case1", "case2"):
            s = S["e1"].get(f"{case}|ours") if key == "default" else S["diag"].get(f"{key}|{case}")
            if not s:
                cells += ["--", "--", "--"]
                continue
            cells += [fmt(s["mcc_z"]), f"{s['mcc_rot_est']['mean']:.2f}" if s.get("mcc_rot_est") else "--",
                      f"{s['shd_cross']['mean']:.1f}" if s.get("shd_cross") else "--"]
        rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    with open(os.path.join(TAB, "diag.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")
    # penalty sweep (Case 1, dataset-level reduction: lambda = a_sp / (a_ind * n_train))
    rows = []
    for a in sorted(S["path"], key=float):
        s = S["path"][a]
        lam = float(a) / (1e-2 * 8000)
        rows.append(f"{float(a):g} & {lam:.3g} & {s['n_edges_cross_est']['mean']:.1f} & {s['tp_cross']['mean']:.1f} & "
                    f"{s['n_edges_all_est']['mean']:.1f} & {s['shd_cross']['mean']:.1f} & {fmt(s['mcc_z'])} \\\\")
    with open(os.path.join(TAB, "path.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")
    if "e3" in S:
        write_e3_table(S)


def write_e3_table(S):
    def num(v, nd=2):
        return "--" if v is None or v != v else f"{v:.{nd}f}"

    def loss(s):
        v = np.array(s["test_loss"])
        return f"{v.mean():.1f}"

    spec = [("e3", "rna_first|none|sp1.0", "RNA first (RNA $\\rightarrow$ protein)"),
            ("e3", "prot_first|none|sp1.0", "Protein first (protein $\\rightarrow$ RNA)"),
            ("e3", "rna_first|shuffled|sp1.0", "RNA first, proteins shuffled"),
            ("e3", "rna_first|none|sp0.1", "RNA first, penalty $\\times0.1$"),
            ("e3", "rna_first|none|sp10.0", "RNA first, penalty $\\times10$"),
            ("e3", "rna_first|none|sp100.0", "RNA first, penalty $\\times100$"),
            ("e3_long", "rna_first|none|sp1.0", "RNA first, 200 epochs, 1 restart")]
    rows = []
    for src, key, lab in spec:
        s = S.get(src, {}).get(key)
        if not s:
            continue
        auc = "--" if s["auroc_mean"] is None else f"{s['auroc_mean']:.2f} $\\pm$ {s['auroc_sd']:.2f}"
        rows.append(f"{lab} & {s['n_runs']} & {s['n_cross_mean']:.1f} & {auc} & "
                    f"{s['frac_pairs_linked_mean']:.2f} ({s['density_mean']:.2f}) & "
                    f"{num(s['jaccard_pair_edges_mean']) if s['n_cross_mean'] > 0 else '--'} & {loss(s)} \\\\")
    with open(os.path.join(TAB, "e3.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
