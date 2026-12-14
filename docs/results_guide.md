# Results guide

The definitive run record is `outputs/reports/astroshield_report.json`; `results_summary.md` is a readable rendering. Stage-specific CSV and JSON files include model-level details.

- **Audit:** `exact_duplicate_rows` is the number of surplus fully identical rows. `repeated_neo_id_count` counts IDs with multiple observations; these are retained. Missing and invalid counts are per column and can overlap.
- **Classification:** hazardous is the positive class. Read precision and recall alongside F1 and ROC-AUC because hazard prevalence may be imbalanced. Confusion matrices use rows as actual labels and columns as predictions in order non-hazardous, hazardous.
- **Regression:** R² describes explained variance; MAE and RMSE are in the target's diameter units. RMSE penalizes large errors more strongly.
- **Clustering:** profiles are feature averages, and silhouette measures cohesion/separation under Spark's clustering evaluator. Neither establishes a physical taxonomy.
- **Storage:** lower byte counts and times are favorable for the measured run; the ratio is CSV bytes divided by Parquet bytes. Results are hardware and filesystem dependent.
- **Plots:** `outputs/plots/` contains charts generated only for stages that returned usable results.

All values are computed from the local run and should be interpreted with the dataset's historical curation and modeling limitations in mind.
