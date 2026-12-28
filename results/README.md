# FS-IAD results

Results behind the project report "How Much Does Learning Add? Meta-Learned Feature Adapters versus a Training-Free Defect Bank for Few-Shot Industrial Anomaly Detection".

## Files

| File | Contents |
|---|---|
| `eval.csv` | Every evaluation row of the final (warm-start) run: fold, category, shots (`k0`, `kd`), seen defect type, support seed, method, subset (`all` / `seen` / `heldout`) and seven metrics (image AUROC/AP/F1-max; pixel AU-PRO/AUROC/F1-max/AP). |
| `stats.csv` | All 448 paired comparisons: mean and median difference, bootstrap 95% CI, categories won/lost, Wilcoxon p-value, Holm-corrected p-value. |
| `tables.md` | Per-category AU-PRO tables (all / seen / held-out) and the comparison table. |
| `positional_diagnostics.csv` | Training-free positional diagnostic: AU-PRO per category, defect type and variant, for 2 and 4 normal shots (parsed from the log below). |
| `logs/final_run_warmstart.log` | Kaggle log of the final run: evaluation summaries and statistics. |
| `logs/final_run_fits_and_training_excerpt.log` | Fixed-bank and positional fits per fold, and the training summary of each fold. |
| `logs/positional_diagnostics_k0_2_and_4.log` | Positional diagnostic with the support-calibrated margin (2 and 4 normal shots). |
| `logs/positional_diagnostics_v1.log` | First positional diagnostic (rotation off, positional radius 1 and 2, simple average). |
| `logs/fusion_parameter_check_first_run.log` | Learned fusion parameters of the first run's checkpoints, plus the first transistor/cable positional check. |
| `scripts/` | Scripts that regenerate the report's figures from `eval.csv` and the diagnostic log. |

## Regenerating the figures

```bash
python scripts/parse_diag.py logs/positional_diagnostics_k0_2_and_4.log positional_diagnostics.csv
mkdir -p out/figs
python scripts/make_figures.py eval.csv positional_diagnostics.csv out
```

## Setting

MVTec AD; 5 leave-categories-out folds (3 test categories each); 2 normal support images (`k0=2`) with 0 or 1 labelled defect image (`kd`); 5 support seeds; every defect type takes a turn as the seen type. The primary metric is pixel AU-PRO (FPR ≤ 0.3).
