# AstroShield: Near-Earth Object Detection and Risk Analytics Using Apache Spark

AstroShield is an academic, end-to-end data engineering and machine learning project for exploring historical close-approach observations of near-Earth objects (NEOs). It uses Apache Spark in **local multi-core mode** (`local[*]`): Spark parallelizes work across cores on one computer. This is not a multi-node cluster and does not claim cross-machine distributed execution.

## Problem and objectives

The pipeline acquires a curated historical CSV mirror, audits data quality, removes exact duplicate rows while retaining repeated asteroid IDs, and prepares different records for hazard classification, diameter regression, and unsupervised clustering. It evaluates Spark MLlib models, compares CSV and Snappy Parquet IO, and writes metrics, plots, models, and a run report.

The dataset is `IvanSher/NASA_Nearest_Earth_Objects_1910-2024`, a historical curated research mirror, not a live NASA API feed. Expected fields are `neo_id`, `name`, `absolute_magnitude`, `estimated_diameter_min`, `estimated_diameter_max`, `orbiting_body`, `relative_velocity`, `miss_distance`, and `is_hazardous`.

## Architecture

`src/data_loader.py` acquires/loads the CSV; `data_audit.py` reports quality; `data_cleaning.py` drops exact duplicate rows and produces task-specific frames. `classification.py`, `regression.py`, and `clustering.py` train MLlib models. `storage_benchmark.py` measures actual filesystem IO and sizes. `visualization.py` creates headless plots and `reporting.py` summarizes computed outputs. See [architecture](docs/architecture.md) and [methodology](docs/methodology.md).

## Requirements and installation

Use Python 3.11 and a compatible Java runtime for the installed PySpark version. Verify Java is available with `java -version`.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset acquisition

The normal run downloads the CSV to `data/raw/nearest-earth-objects(1910-2024).csv` only if it is absent. To download explicitly:

```powershell
python scripts/download_dataset.py
python scripts/download_dataset.py --path data/raw/custom.csv
```

To use another local copy, pass `--dataset path/to/file.csv`. If network access fails, manually download [the dataset CSV](https://huggingface.co/datasets/IvanSher/NASA_Nearest_Earth_Objects_1910-2024/resolve/main/nearest-earth-objects%281910-2024%29.csv) into `data/raw/` (or point `--dataset` to it). AstroShield reports download errors and never generates substitute astronomical records.

## Run

From the repository root:

```powershell
python -m src.main
python scripts/run_project.py --dataset data/raw/custom.csv --output-dir outputs/custom --driver-memory 6g
python -m src.main --stages audit cleaning
python -m src.main --skip storage_benchmark
```

The YAML defaults are in `config/config.yaml`. CLI options include `--config`, `--dataset`, `--output-dir`, `--driver-memory`, `--stages`, and `--skip`. Spark starts as `local[*]`; driver memory defaults to 4 GB. A stage error is included in the JSON/Markdown report, and the process returns a nonzero exit code when a stage fails.

## Pipeline methods

- **Audit and cleaning:** counts null/blank values, invalid numeric data, exact repeated rows, repeated IDs, and hazard labels. Only exact rows are deduplicated. Numeric-invalid rows are excluded from model-ready physical data; task labels/targets are filtered only for the tasks needing them.
- **Classification:** 80/20 seeded split; logistic regression, decision tree, and random forest. Reports accuracy, hazardous-class precision/recall/F1, ROC-AUC, and confusion counts/matrices. The positive class is hazardous.
- **Regression:** predicts `estimated_diameter_max` from magnitude, velocity, and miss distance. The target and other diameter fields are excluded from features. Reports RÂ², MAE, and RMSE.
- **Clustering:** K-Means on standardized magnitude, velocity, and miss distance (`k=3`). Silhouette and profiles describe statistical groupings; they do not establish scientifically validated asteroid classes.
- **Storage:** writes equivalent cleaned rows to CSV and Snappy Parquet, times writes and full reads, checks record counts, and sums actual file sizes. Results depend on machine, filesystem, and Spark settings.

## Outputs

`outputs/reports/` contains `astroshield_report.json`, `results_summary.md`, and audit results. `outputs/metrics/` contains stage metric CSV/JSON files and cluster profiles. `outputs/models/` contains fitted models and cluster assignments; `outputs/benchmarks/` contains storage benchmark results. Charts are under `outputs/plots/`. The cleaned dataset is written to `data/processed/cleaned_neo.parquet`.

## Tests

```powershell
python -m pytest -q
```

Unit tests use small synthetic fixtures only; they do not replace or stand in for the historical project dataset.

## Troubleshooting and limitations

- **Java/Spark startup:** install a supported Java runtime, set `JAVA_HOME` if needed, and verify `java -version`.
- **Windows Hadoop/Parquet writes:** Spark's Hadoop local filesystem may require Hadoop's Windows helper `winutils.exe` (and native libraries such as `hadoop.dll`). First check whether `HADOOP_HOME` already points to a Hadoop installation with `bin\winutils.exe`. If not, identify the Hadoop version bundled with your PySpark installation (`python -c "import glob,os,pyspark; print(glob.glob(os.path.join(os.path.dirname(pyspark.__file__),'jars','hadoop-common-*.jar')))"`) and use a trusted Windows Hadoop build compatible with that version. Set `$env:HADOOP_HOME` to its root (the directory containing `bin`) before running, for example `$env:HADOOP_HOME = 'C:\hadoop'`. The pipeline logs when this prerequisite is absent, records failed filesystem stages, and still attempts independent model and visualization stages. Avoid downloading arbitrary `winutils.exe` files: version and binary provenance matter. Apache Hadoop's Windows shell code resolves `winutils.exe` from the Hadoop home directory and documents `HADOOP_HOME` as the environment setting ([Apache Hadoop source](https://github.com/apache/hadoop/blob/trunk/hadoop-common-project/hadoop-common/src/main/java/org/apache/hadoop/util/Shell.java)).
- **Download errors:** manually place the authentic CSV in `data/raw/` and retry with `--dataset`.
- **Memory/time:** this dataset and local Spark ML jobs can be demanding. Increase `--driver-memory`, reduce configured model sizes, and avoid other memory-heavy processes.
- **Schema:** required columns are validated; incompatible files fail with the missing column names.
- This is an academic analytics demonstration. The labels and curated data are not a live risk service or operational hazard assessment. Model metrics depend on the historical source, feature quality, and random split.

