"""AstroShield command-line pipeline."""
from __future__ import annotations
import argparse, json, logging
from pathlib import Path
from datetime import datetime, timezone
from .config import load_config
from .spark_session import create_spark_session, stop_spark_session
from .data_loader import load_dataset
from .data_audit import audit_dataframe
from .data_cleaning import clean_data
from .classification import run_classification
from .regression import run_regression
from .clustering import run_clustering
from .storage_benchmark import run_storage_benchmark
from .visualization import generate_plots
from .reporting import write_reports
from .utils import ensure_directories

STAGES=["audit","cleaning","classification","regression","clustering","storage_benchmark"]

def _parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description="Run AstroShield local Spark NEO analytics")
    p.add_argument("--config",default=None); p.add_argument("--dataset",default=None); p.add_argument("--output-dir",default=None); p.add_argument("--driver-memory",default=None)
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES,help="Stages to run; dependencies such as audit and cleaning are prepared as needed")
    p.add_argument("--skip",nargs="*",choices=STAGES,default=[])
    return p

def main(argv: list[str] | None=None) -> int:
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args=_parser().parse_args(argv); cfg=load_config(args.config)
    dataset=args.dataset or cfg.dataset_path; output=Path(args.output_dir or cfg.output_dir); dirs=ensure_directories(output)
    if args.driver_memory: cfg.driver_memory=args.driver_memory
    requested=[s for s in args.stages if s not in args.skip]
    spark=None; report={"dataset":{"path":dataset},"stage_failures":{},"stage_warnings":{},"visualizations":[],"execution":{"started_utc":datetime.now(timezone.utc).isoformat(),"spark_mode":"local[*]"}}
    try:
        spark=create_spark_session(cfg.driver_memory,cfg.spark_master,cfg.shuffle_partitions)
        report["execution"].update({"spark_version":spark.version,"parallelism":spark.sparkContext.defaultParallelism})
        df=load_dataset(spark,dataset)
        if "audit" in requested:
            report["audit"]=audit_dataframe(df)
            (dirs["reports"] / "data_audit.json").write_text(json.dumps(report["audit"],indent=2),encoding="utf-8")
        need_clean=any(x in requested for x in ["cleaning","classification","regression","clustering","storage_benchmark"])
        cleaned=clean_data(df) if need_clean else None
        if "cleaning" in requested: report["cleaning"]=cleaned.summary
        if cleaned:
            try:
                cleaned.all_rows.write.mode("overwrite").parquet(str(Path("data/processed")/"cleaned_neo.parquet"))
            except Exception as exc:
                logging.exception("Cleaned Parquet export failed; continuing with downstream stages")
                report["stage_failures"]["cleaned_parquet_export"]=(
                    f"Could not write data/processed/cleaned_neo.parquet: {type(exc).__name__}: {exc}"
                )
            calls={"classification":lambda:run_classification(cleaned.classification,dirs["metrics"],cfg.seed,cfg.train_ratio,cfg.classification,dirs["models"]),
                   "regression":lambda:run_regression(cleaned.regression,dirs["metrics"],cfg.seed,cfg.train_ratio,cfg.regression,dirs["models"]),
                   "clustering":lambda:run_clustering(cleaned.clustering,dirs["metrics"],int((cfg.clustering or {}).get("k",3)),cfg.seed,int((cfg.clustering or {}).get("max_iter",50)),dirs["models"]),
                   "storage_benchmark":lambda:run_storage_benchmark(cleaned.all_rows,dirs["benchmarks"],cfg.parquet_compression)}
            for stage,call in calls.items():
                if stage in requested:
                    try:
                        report[stage]=call()
                        if report[stage].get("artifact_warnings"):
                            report["stage_warnings"][stage]=report[stage]["artifact_warnings"]
                    except Exception as exc: logging.exception("Stage %s failed",stage); report["stage_failures"][stage]=f"{type(exc).__name__}: {exc}"
        try:
            report["visualizations"]=generate_plots(report.get("audit"),report.get("classification"),report.get("regression"),report.get("clustering"),report.get("storage_benchmark"),dirs["plots"])
        except Exception as exc:
            logging.exception("Visualization generation failed")
            report["stage_failures"]["visualizations"]=f"{type(exc).__name__}: {exc}"
        report["execution"]["finished_utc"]=datetime.now(timezone.utc).isoformat()
        write_reports(report,output)
        return 1 if report["stage_failures"] else 0
    except Exception as exc:
        report["stage_failures"]["pipeline"]=f"{type(exc).__name__}: {exc}"; report["execution"]["finished_utc"]=datetime.now(timezone.utc).isoformat()
        write_reports(report,output); logging.exception("Pipeline failed"); return 1
    finally: stop_spark_session(spark)

if __name__ == "__main__": raise SystemExit(main())
