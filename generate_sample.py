"""Generate the explicitly artificial, fixed-seed toy training archive."""
from pathlib import Path
import argparse
import numpy as np
from run_example import synthetic


def main(path):
    group, xy, w, mech, therm, m, t = synthetic()
    np.savez_compressed(path, design=group, train=group<10,
        mechanical_structure=mech[0], loads=mech[1],
        thermal_structure=therm[0], transport=therm[1], gradient=therm[2],
        uniform=therm[3], expansion=therm[4],
        xy_mm=xy, weights=w, mechanical_mm=m, thermal_mm=t)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    main(p.parse_args().output)
