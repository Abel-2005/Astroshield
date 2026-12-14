# Methodology

1. **Acquire and validate.** Load the historical Hugging Face CSV with Spark header and schema inference, then check the nine expected fields.
2. **Audit.** Count rows, exact duplicate rows, distinct and repeated identifiers, missing/invalid numeric values, frequent IDs, and hazard labels.
3. **Clean and prepare.** Drop complete duplicate rows only. Repeated `neo_id` values remain. Exclude null, NaN, infinite numeric measurements from physical-feature frames; then filter labels or positive regression targets only when relevant.
4. **Classify hazard.** Assemble five physical features, split 80/20 with seed 42, and fit logistic regression, decision tree, and random forest. Evaluate from held-out predictions with confusion counts, positive-class metrics, and ROC-AUC.
5. **Regress diameter.** Predict maximum diameter from magnitude, velocity, and miss distance. Diameter is not an input. Compare linear and random forest regression with R², MAE, and RMSE.
6. **Cluster.** Standardize three astrodynamic features and fit seeded K-Means with three clusters. Report cluster populations, mean profiles, and silhouette. These are statistical groupings only.
7. **Benchmark storage.** Write the same cleaned Spark rows to CSV and Snappy Parquet. Time writes and full reads, verify counts, and measure physical output bytes.
8. **Communicate.** Save JSON/CSV measurements, plots, and a Markdown summary. Any failed model stage is captured as a failure rather than a fabricated result.
