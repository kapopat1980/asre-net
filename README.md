# ASRE-Net V2 — duplicate-aware evaluation of a convolution-free spectral–relational network for brain tumor MRI

Code, notebooks and result files for the paper

> **A Lightweight Convolution-Free Spectral–Relational Network for Brain Tumor MRI Classification: Duplicate-Aware Evaluation with Ablation, Pretrained Baselines and Cross-Dataset Analysis**
> Divyakant Meva *et al.* — *[venue, year, DOI: to be added]*

ASRE-Net V2 is a convolution-free classifier with **86,547 parameters**, trained from scratch, that combines adaptive frequency-band learning on block-DCT coefficients (AFBL), sparse cross-scale relational graph evolution (CSRE) and class-conditioned gating (CCRO). This repository contains everything needed to inspect and reproduce the study, **including its negative results**.

## Main findings (all from the files in `results/`)

* **ASRE-Net V2 does not match pretrained networks.** Test accuracy 87.78 ± 0.25 % (5 seeds) vs. 94.8–95.2 % for six ImageNet-pretrained baselines under identical, duplicate-aware splits; ASRE-Net V2 was lower in every seed.
* **None of the four ablated mechanisms showed a measurable benefit** (change in test macro-F1 vs. the full model, points: no afbl +0.68, no cross scale +0.70, fixed graph -0.18, no ccro +0.37; none significant, 5 seeds).
* **Public benchmarks overlap.** 29.0 % of the Kaggle test images have a training image with Pearson r ≥ 0.99 (32×32 grayscale); 851 of 1,505 PMRAM raw images (56.5 %), including **all** pituitary images, are near-duplicates of images in the primary dataset. Only 654 PMRAM images (three classes) are genuinely external.
* **Poor external generalisation.** On those 654 clean images ASRE-Net V2 reaches 44.7 ± 5.7 % accuracy (pretrained: 86.9–94.6 %), although it scored 96.2 % on the overlapping ones.
* **Diagnostics point to reliance on absolute image intensity** (Part 5): brightness shifts of ±0.10 cut its primary-test macro-F1 by 20–29 points (pretrained models: ≤ 3.4 points), and test-time intensity normalisation did not restore external accuracy. This is correlational evidence; the retraining test in Part 5 §6 has **not** been run.

| Model | Params (M) | Test accuracy (%) | Test macro-F1 (%) | PMRAM, all raw images, acc. (%) | PMRAM, clean subset, acc. (%) |
|---|---:|---:|---:|---:|---:|
| ASRE-Net V2 (this work) | 0.087 | 87.78 ± 0.25 | 87.44 ± 0.28 | 73.8 | 44.7 ± 5.7 |
| ResNet-50 | 23.516 | 95.00 ± 0.47 | 94.89 ± 0.49 | 96.2 | 91.8 ± 2.7 |
| DenseNet-121 | 6.958 | 94.83 ± 0.30 | 94.71 ± 0.31 | 94.7 | 88.1 ± 6.0 |
| EfficientNet-B0 | 4.013 | 95.09 ± 0.14 | 94.96 ± 0.16 | 94.5 | 87.6 ± 2.7 |
| MobileNetV3-Large | 4.207 | 95.21 ± 0.30 | 95.11 ± 0.31 | 94.1 | 86.9 ± 3.1 |
| ConvNeXt-Tiny | 27.823 | 95.08 ± 0.18 | 94.98 ± 0.17 | 97.4 | 94.6 ± 1.7 |
| Swin-T | 27.522 | 95.12 ± 0.42 | 95.02 ± 0.44 | 96.3 | 92.0 ± 2.0 |

Mean ± SD over seeds 11, 22, 33, 44, 55. "All raw images" includes the overlapping images and is **not** an independent validation; see the paper.

## Repository layout

```
notebooks/            Part 1-5 Kaggle notebooks (no outputs); the code behind every result
src/asre_net_v2/      importable ASRE-Net V2 model (extracted verbatim from the notebooks)
scripts/
  predict.py          classify one image with a saved checkpoint
  collect_numbers.py  aggregate results/ -> results/summary/*.json (the numbers in the paper)
  make_figures.py     regenerate figures 2-7 of the paper
results/
  part1_ablation/     5 variants x 5 seeds: per-run metrics, histories, test predictions
  part2_multiseed/    ASRE-Net V2, 5 seeds + profile + duplicate audit
  part3_benchmark/    6 pretrained baselines x 5 seeds + profiles
  part4_external/     PMRAM evaluation of all 60 checkpoints, audit list of flagged images
  part5_diagnostics/  appearance statistics, robustness probes, test-time normalisation
  summary/            numbers.json, diagnostics.json (generated)
  checkpoints/        the five ASRE-Net V2 checkpoints (seeds 11-55)
figures/              paper figures 1-7
```

Figure ↔ file: Fig. 1 `figure1_architecture.png`, Fig. 2 `figure2_duplicate_audit.png`, Fig. 3 `figure3_performance.png`, Fig. 4 `figure4_confusion.png`, Fig. 5 `figure5_ablation.png`, Fig. 6 `figure6_external.png`, Fig. 7 `figure7_diagnostics.png`; Appendix B (audit previews) = `results/part2_multiseed/duplicate_audit_flagged.png` and `results/part2_multiseed/duplicate_audit_unflagged.png`.

## Quick start

```bash
pip install -r requirements.txt

# 1. classify a slice with a saved model (research use only)
python scripts/predict.py --checkpoint results/checkpoints/asre_net_v2_full_seed11.pt --image path/to/slice.jpg

# 2. regenerate the paper's numbers and figures from the stored results (no GPU, no data needed)
python scripts/collect_numbers.py
python scripts/make_figures.py
```

```python
import sys; sys.path.insert(0, "src")
from asre_net_v2 import ASRENetV2, Cfg
model = ASRENetV2(num_classes=4, cfg=Cfg())      # 86,547 trainable parameters
```

## Reproducing the experiments (Kaggle)

All experiments were run in Kaggle notebooks on a **Tesla T4**, PyTorch 2.11.0+cu130, Python 3.13. Each notebook is self-contained, finds its inputs under `/kaggle/input`, and skips runs that are already finished, so interrupted sessions can be resumed.

**Data (not included, download from the owners):**
* Primary — Kaggle *Brain Tumor MRI Dataset* (`masoudnickparvar/brain-tumor-mri-dataset`; the version with 5,600 training / 1,600 test images, 1,400 / 400 per class).
* External — PMRAM, *Bangladeshi Brain Cancer – MRI Dataset* (Kaggle mirror `orvile/pmram-bangladeshi-brain-cancer-mri-dataset`; Mendeley Data doi:10.17632/m7w55sw88b.1). We used only the **raw** folder (1,505 images in the Kaggle copy; the dataset description lists 1,600). Please consult each dataset page for licence and terms of use.

**Run order** (GPU hours measured from the stored runs; 5 seeds each):

| Order | Notebook | What it does | Measured training time |
|---|---|---|---|
| 1 | `ASRE_Net_V2_Part2_MultiSeed.ipynb` | duplicate audit, 5-seed ASRE-Net V2 | 1.9 h |
| 2a | `ASRE_Net_V2_Part1_Ablation.ipynb` | ablation (4 variants + repeat of full) | 9.4 h (set `PART2_RESULTS_DIR` to reuse Part 2's full runs) |
| 2b | `ASRE_Net_V2_Part3_Benchmark.ipynb` | 6 pretrained baselines | 5.0 h (needs internet for ImageNet weights) |
| 3 | `ASRE_Net_V2_Part4_External.ipynb` | PMRAM audit + evaluation of every saved checkpoint | minutes |
| 4 | `ASRE_Net_V2_Part5_Diagnostics.ipynb` | domain-shift diagnostics (optional retraining in §6) | minutes (+ ~0.4 h per retraining run) |

Notes: set `EXTERNAL_DIR` (Parts 2, 4, 5) to the PMRAM folder and `EXT_ROOT_CHOICE` to the index of the *Raw* folder shown in the printed list (Kaggle mounts datasets under `/kaggle/input/datasets/<owner>/<name>`; the notebooks resolve near-miss paths). Parts 4–5 find the checkpoints of Parts 1–3 automatically when their saved outputs are attached as inputs. The train/validation split is deterministic given the seed, and every run stores a fingerprint of its validation indices so that identical splits across notebooks can be verified.

## Evaluation protocol in brief

* Images are compared by the Pearson correlation of 32×32 grayscale versions (and by MD5). The training set is split into **clusters** of near-duplicates (r ≥ 0.99 or identical bytes); a stratified group split never separates a cluster; the split stops with an error if the validation set is degenerate.
* All models use the same seeds and splits; comparisons are paired by seed.
* Every external image is audited against all primary images before evaluation; results are reported on all images and on the clean subset.

## Limitations and caveats

* No patient identifiers exist for either dataset, so patient-level independence is **not** guaranteed; the official test set was not de-duplicated.
* The r ≥ 0.99 threshold has no ground truth: at the margin it flags some different slices of similar anatomy and misses some re-processed copies of the same slice (see Appendix B of the paper). Counts are approximate.
* Hyper-parameters were not tuned for any model; baselines (pretrained, 224×224×3) and ASRE-Net V2 (from scratch, 128×128×1) differ in resolution and initialisation.
* Only the five ASRE-Net V2 checkpoints are stored here; the baseline checkpoints (~2 GB) are not. Re-run Part 3 to regenerate them.
* **This is research code. It is not a medical device and must not be used for diagnosis.** The model is known to be fragile to brightness, contrast, noise and scale changes (paper §4.6): in a quick check, a uniform-noise image was classified as "notumor" with probability ≈ 1.0 by the seed-11 checkpoint.

## Citation

Please cite the paper once it is available *[BibTeX to be added]* and, if you use the code or result files, this repository (see `CITATION.cff`).

## License

Code, notebooks, result files and figures: MIT (see `LICENSE`). The datasets are **not** redistributed and remain under their owners' licences.
