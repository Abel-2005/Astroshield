"""Non-interactive plots for pipeline results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Any

def generate_plots(audit: dict | None, classification: dict | None, regression: dict | None, clustering: dict | None, benchmark: dict | None, output_dir: str | Path) -> list[str]:
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True); made = []
    def save(name):
        p = root / name; plt.tight_layout(); plt.savefig(p, dpi=150); plt.close(); made.append(str(p))
    if audit and audit.get("hazard_distribution"):
        items = list(audit["hazard_distribution"].items()); plt.figure(figsize=(6,4)); plt.bar([x[0] for x in items], [x[1] for x in items]); plt.title("Hazard labels"); plt.ylabel("Observations"); save("hazard_distribution.png")
    if classification:
        names=list(classification["metrics"]); keys=["accuracy","precision","recall","f1","roc_auc"]
        plt.figure(figsize=(10,5)); x=np.arange(len(names)); width=.15
        for i,key in enumerate(keys): plt.bar(x+(i-2)*width,[classification["metrics"][n][key] for n in names],width,label=key)
        plt.xticks(x,names,rotation=15); plt.ylim(0,1); plt.ylabel("Score"); plt.title("Classification performance"); plt.legend(); save("classification_performance.png")
        for name, matrix in classification["confusion_matrices"].items():
            plt.figure(figsize=(4,4)); plt.imshow(matrix,cmap="Blues"); plt.colorbar(); plt.xticks([0,1],["Non-hazardous","Hazardous"],rotation=20); plt.yticks([0,1],["Non-hazardous","Hazardous"]); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(name+" confusion matrix")
            for i in range(2):
                for j in range(2): plt.text(j,i,str(matrix[i][j]),ha="center",va="center")
            save("confusion_"+name.lower().replace(" ","_")+".png")
    if regression:
        for name, rows in regression.get("predictions",{}).items():
            if rows:
                actual=[r["actual"] for r in rows]; predicted=[r["predicted"] for r in rows]
                plt.figure(figsize=(6,6)); plt.scatter(actual,predicted,s=8,alpha=.35); low=min(actual+predicted); high=max(actual+predicted); plt.plot([low,high],[low,high],"r--"); plt.xlabel("Actual diameter"); plt.ylabel("Predicted diameter"); plt.title(name+" actual vs predicted"); save("regression_"+name.lower().replace(" ","_")+".png"); break
    if clustering and clustering.get("profiles"):
        p=clustering["profiles"]; plt.figure(figsize=(8,4)); x=np.arange(len(p)); w=.25
        for i,c in enumerate(["average_absolute_magnitude","average_relative_velocity","average_miss_distance"]): plt.bar(x+(i-1)*w,[r[c] for r in p],w,label=c.replace("average_", ""))
        plt.xticks(x,[f"Cluster {r['prediction']}" for r in p]); plt.title("Cluster profiles (different physical scales)"); plt.legend(); save("cluster_profiles.png")
        plt.figure(figsize=(6,4)); plt.bar([f"Cluster {r['prediction']}" for r in p],[r["population"] for r in p]); plt.ylabel("Observations"); plt.title("Cluster populations"); save("cluster_distribution.png")
    if benchmark:
        plt.figure(figsize=(6,4)); plt.bar(["CSV","Parquet"],[benchmark["csv_bytes"],benchmark["parquet_bytes"]]); plt.ylabel("Bytes"); plt.title("Storage size"); save("storage_size.png")
        plt.figure(figsize=(7,4)); labels=["Write","Read"]; x=np.arange(2); plt.bar(x-.18,[benchmark["csv_write_seconds"],benchmark["csv_read_seconds"]],.36,label="CSV"); plt.bar(x+.18,[benchmark["parquet_write_seconds"],benchmark["parquet_read_seconds"]],.36,label="Parquet"); plt.xticks(x,labels); plt.ylabel("Seconds"); plt.title("Storage execution time"); plt.legend(); save("storage_time.png")
    return made
