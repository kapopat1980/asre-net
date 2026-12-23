"""Regenerate the manuscript figures from results/summary/*.json (run scripts/collect_numbers.py first).

Output (figures/): figure2_duplicate_audit.png, figure3_performance.png, figure4_confusion.png,
figure5_ablation.png, figure6_external.png, figure7_diagnostics.png.  Figure 1 (architecture) is a static drawing.
Usage: python scripts/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
N = json.loads((ROOT / "results/summary/numbers.json").read_text())
DG = json.loads((ROOT / "results/summary/diagnostics.json").read_text())
SUMM = pd.read_csv(ROOT / "results/part5_diagnostics/diagnostics_summary.csv")
P, E = N["primary"], N["external"]
CL = ["glioma", "meningioma", "notumor", "pituitary"]
NAMES = {"ASRE-Net V2": "ASRE-Net V2", "resnet50": "ResNet-50", "densenet121": "DenseNet-121", "efficientnet_b0": "EfficientNet-B0",
         "mobilenet_v3_large": "MobileNetV3-L", "convnext_tiny": "ConvNeXt-T", "swin_t": "Swin-T"}
ORDER = list(NAMES); RED, BLUE = "#c0392b", "#2c6fbb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def fig2():
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    sh = N["audit"]["train_cluster_share_per_class"]
    ax[0].bar(CL, [100 * sh[c] for c in CL], color=[BLUE, BLUE, RED, BLUE]); ax[0].set_ylabel("% of training images")
    ax[0].set_title("(a) Training images inside near-duplicate\nclusters (r ≥ 0.99)", fontsize=9)
    for i, c in enumerate(CL): ax[0].text(i, 100 * sh[c] + 1.5, f"{100 * sh[c]:.1f}", ha="center", fontsize=8)
    th = N["audit"]["test_vs_train_corr_at_least"]; ks = list(th)
    ax[1].bar(ks, [th[k] for k in ks], color=BLUE); ax[1].set_xlabel("correlation threshold r"); ax[1].set_ylabel("test images (of 1,600)")
    ax[1].set_title("(b) Test images with a training image\nabove the threshold", fontsize=9)
    for i, k in enumerate(ks): ax[1].text(i, th[k] + 15, str(th[k]), ha="center", fontsize=8)
    pm = N["pmram"]; cn = ["Glioma", "Meningioma", "Normal", "Pituitary"]
    fl, cl = [pm["flagged"][c] for c in cn], [pm["clean"][c] for c in cn]
    ax[2].bar(cn, fl, color=RED, label="near-duplicate of primary (r ≥ 0.99)"); ax[2].bar(cn, cl, bottom=fl, color=BLUE, label="no counterpart (clean)")
    ax[2].set_ylabel("PMRAM raw images"); ax[2].set_title("(c) PMRAM raw images vs. primary dataset", fontsize=9); ax[2].legend(fontsize=7, loc="upper right"); ax[2].set_ylim(0, 520)
    plt.tight_layout(); plt.savefig(OUT / "figure2_duplicate_audit.png", dpi=200); plt.close()


def fig3():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for g in ORDER:
        m, s = P[g]["macro_f1"]
        ax[0].errorbar(P[g]["params"] / 1e6, m, yerr=s, fmt="o", ms=8, capsize=3, color=RED if g == "ASRE-Net V2" else BLUE)
        ax[0].annotate(NAMES[g], (P[g]["params"] / 1e6, m), fontsize=7.5, xytext=(5, -9 if g in ("resnet50", "convnext_tiny") else 5), textcoords="offset points")
    ax[0].set_xscale("log"); ax[0].set_xlabel("parameters (millions, log scale)"); ax[0].set_ylabel("test macro-F1 (mean ± SD, 5 seeds)")
    ax[0].set_title("(a) Accuracy vs. model size", fontsize=9); ax[0].grid(alpha=.3)
    x = np.arange(4); w = 0.11
    for i, g in enumerate(ORDER):
        ax[1].bar(x + (i - 3) * w, P[g]["recall_per_class"], w, label=NAMES[g], color=RED if g == "ASRE-Net V2" else plt.cm.Blues(0.35 + 0.09 * i))
    ax[1].set_xticks(x); ax[1].set_xticklabels(CL); ax[1].set_ylim(0.6, 1.02); ax[1].set_ylabel("per-class recall (test, pooled over seeds)")
    ax[1].set_title("(b) Per-class recall", fontsize=9); ax[1].legend(fontsize=6.5, ncol=2, loc="lower right")
    plt.tight_layout(); plt.savefig(OUT / "figure3_performance.png", dpi=200); plt.close()


def fig4():
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.8))
    for a, g in zip(ax, ["ASRE-Net V2", "mobilenet_v3_large"]):
        cm = np.array(P[g]["cm_sum"], float); d = cm / cm.sum(1, keepdims=True); a.imshow(d, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4): a.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", color="white" if d[i, j] > .5 else "black", fontsize=8)
        a.set_xticks(range(4)); a.set_yticks(range(4)); a.set_xticklabels(CL, rotation=35, ha="right", fontsize=8); a.set_yticklabels(CL, fontsize=8)
        a.set_xlabel("predicted"); a.set_ylabel("true"); a.set_title(NAMES[g], fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "figure4_confusion.png", dpi=200); plt.close()


def fig5():
    a = N["ablation"]["paired_vs_full"]; vs = ["no_afbl", "no_cross_scale", "fixed_graph", "no_ccro"]
    lab = {"no_afbl": "w/o AFBL\n(frozen bands)", "no_cross_scale": "w/o cross-scale\nlinks", "fixed_graph": "w/o graph\nevolution", "no_ccro": "w/o CCRO\ngating"}
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for i, v in enumerate(vs):
        d = np.array(a[v]["per_seed_test_delta"]) * 100
        ax.scatter([i] * 5 + np.linspace(-.12, .12, 5), d, color="#888", s=22, zorder=3)
        ax.errorbar(i, d.mean(), yerr=d.std(ddof=1), fmt="D", color=RED, capsize=5, ms=7, zorder=4)
    ax.axhline(0, color="k", lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels([lab[v] for v in vs]); ax.set_ylabel("Δ test macro-F1 vs. full model (points)")
    ax.set_title("Paired ablation (5 seeds): dots = seeds, diamond = mean ± SD\n(values above 0 mean the simpler variant scored higher)", fontsize=9); ax.grid(axis="y", alpha=.3)
    plt.tight_layout(); plt.savefig(OUT / "figure5_ablation.png", dpi=200); plt.close()


def fig6():
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.0)); x = np.arange(len(ORDER))
    ax[0].bar(x - 0.2, [100 * E[g]["all"]["acc"][0] for g in ORDER], 0.4, label="all 1,505 raw images (56.5% contaminated)", color="#b8b8b8")
    ax[0].bar(x + 0.2, [100 * E[g]["clean"]["acc"][0] for g in ORDER], 0.4, yerr=[100 * E[g]["clean"]["acc"][1] for g in ORDER], capsize=3,
              label="clean subset (n = 654)", color=[RED if g == "ASRE-Net V2" else BLUE for g in ORDER])
    ax[0].set_xticks(x); ax[0].set_xticklabels([NAMES[g] for g in ORDER], rotation=35, ha="right", fontsize=8); ax[0].set_ylabel("accuracy (%)")
    ax[0].set_ylim(0, 125); ax[0].set_yticks(range(0, 101, 20)); ax[0].legend(fontsize=7, loc="upper center", frameon=False); ax[0].set_title("(a) External accuracy (PMRAM)", fontsize=9)
    x3 = np.arange(3)
    for i, g in enumerate(ORDER):
        ax[1].bar(x3 + (i - 3) * 0.11, [100 * r for r in E[g]["clean"]["recall"][:3]], 0.11, label=NAMES[g], color=RED if g == "ASRE-Net V2" else plt.cm.Blues(0.35 + 0.09 * i))
    ax[1].set_xticks(x3); ax[1].set_xticklabels(["glioma", "meningioma", "notumor"]); ax[1].set_ylabel("recall on clean subset (%)")
    ax[1].set_ylim(0, 125); ax[1].set_yticks(range(0, 101, 20)); ax[1].legend(fontsize=6.5, ncol=4, loc="upper center", frameon=False)
    ax[1].set_title("(b) Per-class recall, clean subset (no pituitary images remain)", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "figure6_external.png", dpi=200); plt.close()


def fig7():
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6)); perts = list(DG["rob"]); x = np.arange(len(perts))
    ax[0].bar(x - 0.2, [DG["rob"][p]["asre"] for p in perts], 0.4, color=RED, label="ASRE-Net V2")
    bm = [DG["rob"][p]["base_mean"] for p in perts]
    lo = [DG["rob"][p]["base_mean"] - DG["rob"][p]["base_min"] for p in perts]; hi = [DG["rob"][p]["base_max"] - DG["rob"][p]["base_mean"] for p in perts]
    ax[0].bar(x + 0.2, bm, 0.4, yerr=[lo, hi], capsize=2, color=BLUE, label="pretrained models (mean, min–max of 6)")
    ax[0].set_xticks(x); ax[0].set_xticklabels(perts, rotation=45, ha="right", fontsize=7.5); ax[0].set_ylabel("Δ macro-F1 on primary test (points)")
    ax[0].legend(fontsize=7.5, loc="lower left"); ax[0].grid(axis="y", alpha=.3); ax[0].set_title("(a) Robustness to controlled perturbations", fontsize=9)
    var = ["as trained", "moment match", "percentile stretch", "histogram match"]
    for m, col, nm in [("ASRE-Net V2 (Part 2)", RED, "ASRE-Net V2"), ("resnet50", BLUE, "ResNet-50"), ("mobilenet_v3_large", "#7fb3e6", "MobileNetV3-L")]:
        s = SUMM[SUMM.model == m].set_index("input").loc[var]
        ax[1].plot(range(4), s.pmram_clean_acc, "o-", color=col, label=f"{nm}: PMRAM clean")
        ax[1].plot(range(4), s.primary_test_acc, "s--", color=col, alpha=.55, label=f"{nm}: primary test")
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(["as trained", "moment\nmatch", "percentile\nstretch", "histogram\nmatch"], fontsize=8)
    ax[1].set_ylabel("accuracy (%)"); ax[1].set_ylim(20, 100); ax[1].grid(alpha=.3)
    ax[1].legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    ax[1].set_title("(b) Test-time intensity normalisation (no retraining)", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "figure7_diagnostics.png", dpi=200, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    for f in (fig2, fig3, fig4, fig5, fig6, fig7): f()
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("figure*.png"))))
