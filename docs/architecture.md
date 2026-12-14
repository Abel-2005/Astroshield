# Architecture and data flow

```text
Historical CSV -> acquisition/schema validation -> Spark DataFrame
                                        |-> quality audit -> JSON report
                                        |-> exact-row deduplication -> task frames
                                             |-> hazard classification (MLlib)
                                             |-> diameter regression (MLlib)
                                             |-> standardized K-Means (MLlib)
                                             |-> CSV/Parquet IO benchmark
                    metrics + model artifacts + plots -> final JSON/Markdown report
```

`src.main` coordinates stages and owns Spark lifecycle. `config.py` reads YAML and CLI overrides. Loader, audit, and cleaning modules keep data concerns separate from model modules. Visualization uses Matplotlib's noninteractive Agg backend. `scripts/` provides direct run/download entry points. All Spark computation uses `local[*]` on one host.
