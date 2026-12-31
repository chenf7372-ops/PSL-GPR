"""Replay aggregate statistics from the current manuscript (rounded table data)."""
import csv
import sys
from pathlib import Path
from statistics import mean, stdev


def rows(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(root):
    detail = root / "elevation_decomposition_rank30.csv"
    if detail.exists():
        for item in rows(detail):
            p2, r2, cross, total = (float(item[k]) for k in (
                "projection_mse_udeg2", "regression_mse_udeg2",
                "interaction_udeg2", "prediction_mse_udeg2"))
            if abs(p2 + r2 + cross - total) > 0.021:
                raise ValueError("Inconsistent rounded decomposition for " + item["method"])
            ratio = (r2 / p2) ** 0.5
            interaction = cross / (2 * (p2 * r2) ** 0.5)
            print(item["method"], f"rho={ratio:.2f}, gamma={interaction:.3f} (Table S6)")
    for r in rows(root/"independent_elevation.csv"):
        p,e,t=map(float,(r["projection_rms_udeg"],r["regression_rms_udeg"],r["prediction_rms_udeg"]))
        gamma=(t*t-p*p-e*e)/(2*p*e)
        assert -1 <= gamma <= 1
        if r["rank"]=="30" and not detail.exists():
            print(r["method"],f"rho={e/p:.2f}, gamma={gamma:.3f} (from rounded values)")
    data=rows(root/"repeated_split_mae.csv")
    for ds in ("I","II"):
        subset=[x for x in data if x["dataset"]==ds]
        for output in ("elevation_udeg","phase_mdeg"):
            for stage in ("projection","prediction"):
                g=[float(x[f"greedy_{stage}_{output}"]) for x in subset]
                b=[float(x[f"balanced_{stage}_{output}"]) for x in subset]
                diff=[v-u for u,v in zip(g,b)]
                print(ds,stage,output,f"{mean(g):.2f} -> {mean(b):.2f}",
                      f"paired mean/SD {mean(diff):.2f}/{stdev(diff):.2f}, wins={sum(d<0 for d in diff)}/5")


if __name__=="__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "data"))
