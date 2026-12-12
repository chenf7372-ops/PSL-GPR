from collections import defaultdict
from pathlib import Path
import argparse
import math

parser = argparse.ArgumentParser(description="Recompute Tables 8, 9 and S20 from supplied summaries.")
parser.add_argument("directory", type=Path)
root = parser.parse_args().directory
if not __debug__:
    parser.error("Run without -O to enable consistency checks.")
from statistics import mean, median, stdev
from math import sqrt
import csv

def groups(name, keys):
    result = defaultdict(list)
    with (root / name).open(newline="") as stream:
        for row in csv.DictReader(stream):
            result[tuple(row[k] for k in keys)].append(row)
    return result

print("Table 8: coverage (%), SD (pp), width, Winkler")
for key, rows in groups("table8_splits.csv", ["metric","method"]).items():
    assert len({r["repeat"] for r in rows}) == len(rows) == 5
    assert all(math.isclose(float(r["coverage"]),int(r["covered"])/int(r["n_test"])) for r in rows)
    cov = [100*int(r["covered"])/int(r["n_test"]) for r in rows]
    print(*key, round(mean(cov),1), round(stdev(cov),1),
          *(format(mean(float(r[k]) for r in rows),".6g") for k in ["width","winkler"]))

print("Table 9: baseline RMS, corrected RMS, median gain recovery, improved count")
for key, rows in groups("table9_cases.csv", ["layout","method","bits"]).items():
    if key[0] == "2_subarrays" and key[1:] != ("PSL-GPR", "8"):
        continue
    assert len({r["sample_id"] for r in rows}) == len(rows) == 118
    gain = [float(r["gain_recovery_dB"]) for r in rows]
    print(*key, *(round(sqrt(mean(float(r[k])**2 for r in rows)),3)
          for k in ["baseline_phase_rms_deg","phase_rms_deg"]),round(median(gain),4),sum(v>1e-9 for v in gain))

print("Gain calibration multiplier ranges")
for key, values in groups("table8_oof_quantiles.csv", ["metric", "method"]).items():
    if key[0] == "gain_loss_dB":
        multipliers = [float(v["q"]) for v in values]
        print(key[1], min(multipliers), max(multipliers))
print("Table S20")

with (root / "case_sums.csv").open(newline="", encoding="utf-8") as stream:
    pairs = defaultdict(list)
    for row in csv.DictReader(stream):
        pairs[row["train_seed"]].append(row)
with (root / "paired_by_training_set.csv").open(newline="", encoding="utf-8") as stream:
    guide = {row["train_seed"]: row for row in csv.DictReader(stream)}
assert set(pairs) == set(guide) and len(guide) == 10
holdout = None
reductions = []
summary = defaultdict(list)
for seed, rows in pairs.items():
    ids = tuple((r["sample_id"], r["design_id"]) for r in rows)
    assert len(ids) == 115 and len({design for _, design in ids}) == 18
    if holdout is None:
        holdout = ids
    assert ids == holdout
    for metric in ("total", "mechanical"):
        denom = math.fsum(float(r[f"{metric}_energy"]) for r in rows)
        errors = {}
        for model in ("equal", "weighted"):
            sse = math.fsum(float(r[f"{metric}_sse_{model}"]) for r in rows)
            errors[model] = 100 * math.sqrt(sse / denom)
        difference = errors["weighted"] - errors["equal"]
        reduction = 100 * (1 - errors["weighted"] / errors["equal"])
        for key, value in {
            f"{metric}_equal_pct": errors["equal"],
            f"{metric}_weighted_pct": errors["weighted"],
            f"{metric}_weighted_minus_equal_pp": difference,
            f"{metric}_relative_reduction_pct": reduction,
        }.items():
            assert math.isclose(value,float(guide[seed][key]),rel_tol=1e-11,abs_tol=1e-11), (seed,key)
        summary[metric + " paired reduction (%)"].append(reduction)
        if metric == "total":
            for model, value in errors.items():
                summary[model + " total error (%)"].append(value)
            reductions.append(reduction)
print(f"Verified {len(reductions)} training groups. Improvement: {sum(x>0 for x in reductions)}/10. Median reduction: {median(reductions):.1f}%.")

for label, values in summary.items():
    print(label, "min / median / max", *(round(v, 4) for v in [min(values), median(values), max(values)]))
