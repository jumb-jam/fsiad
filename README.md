# FS-IAD: Meta-Learned Feature Adapters for Few-Shot Industrial Anomaly Detection

Course project: **how much does learning add over a strong training-free baseline when a new product
has only a few normal images and one labelled defect?**

Starting from AnomalyDINO (nearest-neighbour matching of frozen DINOv2 patch features), reproduced exactly,
the project adds:

- a **fixed defect bank** with a bounded-bonus score, `s = d_N + λ·exp(−d_D / τ_D)`, with λ and τ_D chosen by grid search on training categories;
- a **residual feature adapter** (linear or MLP, identity at initialisation) and learned score fusion, meta-trained episodically on other categories;
- a training-free **positional term** whose margin is calibrated on the support images.

Everything is evaluated on MVTec AD with 5 leave-categories-out folds, 5 support seeds, every defect type
in turn as the seen type, and paired category-level statistics (Wilcoxon, bootstrap CI, Holm).

## Key results (pixel AU-PRO, 2 normal images)

| Comparison | Mean Δ | Categories won/lost | p |
|---|---|---|---|
| Fixed defect bank vs baseline (1 defect image) | +1.10 | 12/3 | 0.005 |
| ... on the seen defect type | +2.56 | 15/0 | 6e-5 |
| Random-patch control vs baseline | −0.41 | 3/12 | 0.035 |
| Linear adapter vs fixed bank (pre-specified primary pair) | +0.18 | 9/6 | 0.19 |
| Linear adapter vs same model without adapter (no defect image) | +0.44 | 15/0 | 6e-5 |
| Learned fusion vs grid-searched fusion | −0.06 | 8/7 | 0.98 |

One labelled defect does most of the work. The adapter adds a small but very consistent gain, mostly on
held-out defect types. Learned fusion matches the grid search once warm-started. Positional matching repairs
logical defects (transistor +5.8 to +6.9) but cannot be switched on reliably using other categories.
Baseline reproduction (1 shot): image AUROC 96.5, pixel AUROC 96.3, AU-PRO 91.7, identical to the AnomalyDINO paper.

## Project materials

| What | Where |
|---|---|
| Final report (PDF, 6 pages) | [`report/FS-IAD_report.pdf`](report/FS-IAD_report.pdf) |
| All results: per-support evaluation table, statistics, per-category tables, diagnostics, run logs | [`results/`](results/) |
| Literature: all 23 cited papers with links | [`LITERATURE.md`](LITERATURE.md) |
| Dataset | MVTec AD ([official page](https://www.mvtec.com/company/research/datasets/mvtec-ad)); used via the Kaggle copy [`ipythonx/mvtec-ad`](https://www.kaggle.com/datasets/ipythonx/mvtec-ad) |

## Code layout

```
configs/default.yaml        all settings (paths set for Kaggle)
fsiad/
  data.py                   MVTec index, image/mask loading, patch labels
  preprocess.py             rotation + PCA background mask (as in AnomalyDINO)
  backbone.py               DINOv2 ViT-S/14, 448 px, last-layer patch tokens
  cache.py                  run DINOv2 once, save features per category
  scoring.py                cosine kNN, soft-min, fusion, image score, maps
  metrics.py                image AUROC/AP/F1-max, pixel AU-PRO/AUROC/F1-max/AP (CPU reference)
  gpu_eval.py               full-resolution maps + exact pixel metrics on the GPU
  folds.py                  5 folds x 3 test categories, 2 validation categories
  adapters.py               linear and MLP adapters (identity at init); low-rank kept as a contingency
  model.py                  adapter + top-k soft-min + bounded-bonus fusion
  episodes.py               category data, supports, banks, training episodes
  losses.py                 pairwise logistic (AUROC surrogate) losses
  positional.py             position-aware kNN, support-calibrated margin, positional add-on
  runner.py                 paired evaluation of all methods (+pos variants)
  stats.py                  Wilcoxon, bootstrap CI, Holm
scripts/
  01_cache_features.py      DINOv2 once -> feature cache (~5.6 GB)
  02_reproduce_baseline.py  AnomalyDINO reproduction (1/2/4 shots)
  03_train.py               --method fixed_bank | positional | linear | mlp | fusion, per fold
  04_evaluate.py            all methods on each fold's unseen test categories
  05_stats.py               tables and significance tests
  06_diagnostics.py         training-free positional diagnostics, fusion-parameter check
tests/                      sanity tests (pytest)
results/                    results of the final run (see results/README.md)
```

## Folds (fixed, fold_seed = 0)

| Fold | Test | Validation |
|---|---|---|
| 0 | leather, hazelnut, capsule | wood, bottle |
| 1 | wood, bottle, pill | tile, metal_nut |
| 2 | tile, metal_nut, toothbrush | carpet, cable |
| 3 | carpet, cable, zipper | grid, transistor |
| 4 | grid, transistor, screw | leather, hazelnut |

## Reproducing the results (Kaggle, GPU T4 x2, Internet on)

**1. Cache features once** (inputs: the `ipythonx/mvtec-ad` dataset). Keep the notebook's output: later runs use it as an input.

```python
!git clone https://github.com/jumb-jam/fsiad.git /kaggle/working/fsiad
%cd /kaggle/working/fsiad
!python -m pytest tests -q
!python scripts/01_cache_features.py
!python scripts/02_reproduce_baseline.py          # optional: baseline reproduction
```

**2. Full run** (inputs: the dataset and the notebook output holding `cache/`; about 4 hours).

```python
import kagglehub, glob, os, subprocess
DATA = kagglehub.dataset_download("ipythonx/mvtec-ad")
CACHE = os.path.dirname(glob.glob('/kaggle/input/**/cache/bottle.pt', recursive=True)[0])
C = f"--set cache_dir={CACHE} data_root={DATA} eval_every=100"
T = "python scripts/03_train.py"
def run(jobs):
    ps = [subprocess.Popen(j, shell=True) for j in jobs]
    for p in ps: p.wait()

# fixed banks (needed first: learned models warm-start from them) and positional fits
run([f"CUDA_VISIBLE_DEVICES=0 bash -c '{T} --fold 0 --method fixed_bank {C} && {T} --fold 1 --method fixed_bank {C} && {T} --fold 2 --method fixed_bank {C}'",
     f"CUDA_VISIBLE_DEVICES=1 bash -c '{T} --fold 3 --method fixed_bank {C} && {T} --fold 4 --method fixed_bank {C} && "
     + " && ".join(f"{T} --fold {f} --method positional {C}" for f in range(5)) + "'"])
# meta-training
for f in range(5):
    run([f"CUDA_VISIBLE_DEVICES=0 bash -c '{T} --fold {f} --method linear {C} && {T} --fold {f} --method fusion {C}'",
         f"CUDA_VISIBLE_DEVICES=1 {T} --fold {f} --method mlp {C}"])
# evaluation and statistics
!CUDA_VISIBLE_DEVICES=0 python scripts/04_evaluate.py --folds 0 2 4 --out eval_a.csv {C} & CUDA_VISIBLE_DEVICES=1 python scripts/04_evaluate.py --folds 1 3 --out eval_b.csv {C}; wait
import pandas as pd
r = "/kaggle/working/results"
pd.concat([pd.read_csv(f"{r}/eval_a.csv"), pd.read_csv(f"{r}/eval_b.csv")]).to_csv(f"{r}/eval.csv", index=False)
!python scripts/05_stats.py
```

**3. Positional diagnostics** (training-free, about 20 minutes per shot setting):

```python
!python scripts/06_diagnostics.py --set cache_dir={CACHE}
!python scripts/06_diagnostics.py --k0 4 --out diagnostics_k4.csv --set cache_dir={CACHE}
```

Outputs are written to `/kaggle/working/results/`. To run locally or on Colab, install `requirements.txt`
and set `data_root`, `cache_dir`, `results_dir` and `device` in `configs/default.yaml`.

## Faithfulness to AnomalyDINO

- Preprocessing, features, rotation (8 angles), masking (capsule, hazelnut, pill, screw, toothbrush; test
  images only), 1-NN cosine distance, top-1% image score, bilinear upsampling + Gaussian blur (σ = 4), reference
  selection per seed and the metric code follow the AnomalyDINO repository.
- AnomalyDINO dilates/closes its background mask on the flattened (P, 1) array rather than the 2-D grid. This
  quirk is kept on purpose so numbers match; a test checks equality.
- Differences: features are cached in float16 (distances computed in float32), and the mask PCA uses a fixed
  random seed. Both affect metrics only in the 3rd to 4th decimal.
