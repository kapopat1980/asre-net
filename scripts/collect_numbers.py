"""Aggregate the per-run result files in results/ into the numbers used in the paper.

Writes results/summary/numbers.json (main, ablation, external, audit) and
results/summary/diagnostics.json (Part 5).  No GPU or data needed.
Usage: python scripts/collect_numbers.py
"""
import csv, collections, json, re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SEEDS = [11, 22, 33, 44, 55]
BASE = ["resnet50", "densenet121", "efficientnet_b0", "mobilenet_v3_large", "convnext_tiny", "swin_t"]
MET = ["accuracy", "macro_f1", "cohen_kappa", "roc_auc_ovr", "macro_precision", "macro_recall"]
load = lambda p: json.loads(Path(p).read_text())


def f1_present(cm, present):
    tp = cm.diagonal().astype(float)
    prec, rec = tp / np.maximum(cm.sum(0), 1), tp / np.maximum(cm.sum(1), 1)
    f = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return f[present].mean()


def main():
    p1, p2, p3, p4 = (RES / n for n in ("part1_ablation", "part2_multiseed", "part3_benchmark", "part4_external"))
    runs = {"ASRE-Net V2": {s: load(p2 / f"full_seed{s}/results.json") for s in SEEDS}}
    for m in BASE:
        runs[m] = {s: load(p3 / f"{m}_seed{s}/results.json") for s in SEEDS}
    prof, aprof = load(p3 / "profiles.json"), load(p2 / "profile.json")
    N = {"primary": {}}
    for g, by in runs.items():
        t = {k: [by[s]["test"][k] for s in SEEDS] for k in MET}
        e = {k: (float(np.mean(v)), float(np.std(v, ddof=1))) for k, v in t.items()}
        vf = [by[s]["val"]["macro_f1"] for s in SEEDS]
        e["val_f1"] = (float(np.mean(vf)), float(np.std(vf, ddof=1)))
        e["epochs"] = float(np.mean([by[s].get("epochs_run", 100) for s in SEEDS]))
        e["best_epoch"] = float(np.mean([by[s]["best_epoch"] for s in SEEDS]))
        e["hours"] = float(np.mean([by[s]["train_seconds"] for s in SEEDS]) / 3600)
        cm = sum(np.array(by[s]["test"]["confusion_matrix"]) for s in SEEDS)
        e["recall_per_class"] = (cm.diagonal() / cm.sum(1)).tolist(); e["cm_sum"] = cm.tolist()
        pr = aprof if g == "ASRE-Net V2" else prof[g]
        e["params"] = pr["parameters"]
        e["gflops"] = pr.get("GFLOPs_per_image_matmul_only", pr.get("GFLOPs_per_image_matmul_conv_only"))
        e["lat1"] = pr["latency_ms_batch1"]
        N["primary"][g] = e
    N["paired_primary"] = {}
    for m in BASE:
        d = np.array([runs["ASRE-Net V2"][s]["test"]["macro_f1"] - runs[m][s]["test"]["macro_f1"] for s in SEEDS])
        N["paired_primary"][m] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "asre_better": int((d > 0).sum()),
                                  "p": float(stats.ttest_1samp(d, 0).pvalue)}
    N["fingerprint_identical_across_models"] = all(len({runs[g][s]["val_fingerprint"] for g in runs}) == 1 for s in SEEDS)
    N["val_sizes"] = {s: int(np.array(runs["ASRE-Net V2"][s]["val"]["confusion_matrix"]).sum()) for s in SEEDS}
    N["val_per_class_seed11"] = np.array(runs["ASRE-Net V2"][11]["val"]["confusion_matrix"]).sum(1).tolist()

    # ---- external ----
    e = load(p4 / "external_all_models.json")
    rows = list(csv.DictReader(open(p4 / "external_audit_flagged.csv", newline="")))
    cls = lambda p: re.search(r"512(\w+)/", p).group(1)
    flag = collections.Counter(cls(r["external_path"]) for r in rows)
    tot = {"Glioma": 373, "Meningioma": 363, "Normal": 396, "Pituitary": 373}   # raw-folder class counts reported by the audit
    cr = np.array([float(r["max_corr"]) for r in rows])
    N["pmram"] = {"total": tot, "flagged": dict(flag), "clean": {k: tot[k] - flag[k] for k in tot},
                  "flagged_corr_min": float(cr.min()), "flagged_corr_median": float(np.median(cr)), "frac_ge_0999": float((cr >= 0.999).mean())}
    ext = {}
    for g, rr in e["per_run"].items():
        if g.startswith("ablation"):
            continue
        out = {}
        for sub in ("all", "clean"):
            cms = [np.array(v[sub]["confusion_matrix"]) for v in rr.values()]
            sup = cms[0].sum(1); pres = sup > 0
            acc = [c.diagonal().sum() / c.sum() for c in cms]
            rec = np.mean([c.diagonal() / np.maximum(c.sum(1), 1) for c in cms], axis=0)
            f1 = [f1_present(c, pres) for c in cms]
            out[sub] = {"n": int(cms[0].sum()), "support": sup.tolist(), "acc": (float(np.mean(acc)), float(np.std(acc, ddof=1))),
                        "macro_f1_present": (float(np.mean(f1)), float(np.std(f1, ddof=1))), "recall": rec.tolist(),
                        "bal_acc_present": float(rec[pres].mean()), "cm_sum": sum(cms).tolist()}
        ext["ASRE-Net V2" if g.startswith("ASRE") else g] = out
    N["external"] = ext
    N["gap"] = {("ASRE-Net V2" if k.startswith("ASRE") else k): v for k, v in e["generalisation_gap"].items()}
    A = e["per_run"]["ASRE-Net V2 (Part 2)"]; pe = {}
    for m in BASE:
        d = []
        for s in map(str, SEEDS):
            ca, cb = np.array(A[s]["clean"]["confusion_matrix"]), np.array(e["per_run"][m][s]["clean"]["confusion_matrix"])
            d.append(f1_present(ca, ca.sum(1) > 0) - f1_present(cb, ca.sum(1) > 0))
        d = np.array(d); pe[m] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)), "asre_better": int((d > 0).sum())}
    N["paired_external_clean"] = pe
    N["ablation"] = load(p1 / "ablation_summary.json")
    N["audit"] = load(p2 / "duplicate_audit.json")
    (RES / "summary").mkdir(exist_ok=True)
    (RES / "summary" / "numbers.json").write_text(json.dumps(N, indent=1, default=float))

    # ---- Part 5 diagnostics ----
    D = RES / "part5_diagnostics"
    rob, f1 = pd.read_csv(D / "robustness_drop.csv", index_col=0), pd.read_csv(D / "robustness_f1.csv", index_col=0)
    app, summ = pd.read_csv(D / "appearance_stats.csv"), pd.read_csv(D / "diagnostics_summary.csv")
    base = [c for c in rob.columns if not c.startswith("ASRE")]
    diag = {"rob": {p: {"asre": float(rob.loc[p, "ASRE-Net V2 (Part 2)"]), "base_min": float(rob.loc[p, base].min()),
                        "base_max": float(rob.loc[p, base].max()), "base_mean": float(rob.loc[p, base].mean())} for p in rob.index if p != "none"},
            "rob_base": base, "f1_none": {c: float(f1.loc["none", c]) for c in f1.columns},
            "app": app.round(3).to_dict(orient="records"), "norm": summ.round(2).to_dict(orient="records")}
    (RES / "summary" / "diagnostics.json").write_text(json.dumps(diag, indent=1))
    a = N["primary"]["ASRE-Net V2"]
    print(f"ASRE-Net V2 test accuracy {100*a['accuracy'][0]:.2f} ± {100*a['accuracy'][1]:.2f} | macro-F1 {100*a['macro_f1'][0]:.2f} | params {a['params']:,}")
    print("wrote results/summary/numbers.json and diagnostics.json")


if __name__ == "__main__":
    main()
