"""Persist a machine-readable and readable execution summary."""
from pathlib import Path
from typing import Any
import json

def write_reports(report: dict[str, Any], output_dir: str | Path) -> None:
    root=Path(output_dir); (root/"reports").mkdir(parents=True,exist_ok=True); (root/"metrics").mkdir(parents=True,exist_ok=True)
    (root/"reports"/"astroshield_report.json").write_text(json.dumps(report,indent=2,default=str,allow_nan=True),encoding="utf-8")
    sections=["audit","cleaning","classification","regression","clustering","storage_benchmark","stage_failures","stage_warnings","visualizations","execution"]
    lines=["# AstroShield Results Summary","","Computed outputs are measurements from this run. Interpretations are kept separate from computed metrics."]
    for key in sections:
        lines += ["",f"## {key.replace('_',' ').title()}","", "```json", json.dumps(report.get(key),indent=2,default=str,allow_nan=True), "```"]
    lines += ["", "## Storage interpretation", "Parquet stores data in columnar files and supports compression, which can reduce analytical scan and storage costs. Actual timing and size depend on the machine and data layout."]
    (root/"reports"/"results_summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
