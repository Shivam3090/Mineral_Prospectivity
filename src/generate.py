"""Generate a synthetic 50 x 50 km exploration property in an Ontario greenstone belt.

Grid of 200 x 200 cells, 250 m each. Writes data/raw/:
  layers.npz        geology, fault, magnetics and till-geochemistry grids
  deposits.csv      every gold deposit, with a flag for whether it is already known

How the gold got there (the truth the model has to recover):
  gold sits close to the main fault, in volcanic and sedimentary rock,
  and near the edges of small granite intrusions.
How the till got there:
  glaciers flowed from the north-northeast and smeared each deposit's gold
  2-6 km down-ice (to the south-southwest). Till samples therefore show
  anomalies where the gold is NOT; following them naively drills the wrong place.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

SEED = 21
N = 200            # cells per side
CELL_KM = 0.25
ICE_FLOW = np.array([-0.5, -0.866])   # (east, north) unit vector: ice moved toward 210 degrees
N_DEPOSITS = 60
N_KNOWN = 35


def smooth_field(rng, sigma):
    f = ndimage.gaussian_filter(rng.normal(size=(N, N)), sigma)
    return (f - f.mean()) / f.std()


def main():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:N, 0:N].astype(float)   # row = north index, col = east index

    # Main fault: an east-west shear zone that wanders north and south.
    fault_row = 100 + 18 * np.sin(xx[0] / 28) + 6 * np.sin(xx[0] / 9)
    dist_fault_km = np.abs(yy - fault_row[None, :]) * CELL_KM

    # Rock types: volcanic belt around the fault, a narrow sedimentary strip on it,
    # granite to the north and south, and small granite intrusions inside the belt.
    belt = dist_fault_km < 9 + 1.5 * smooth_field(rng, 15)
    lith = np.where(belt, 1, 0)                       # 0 granite, 1 volcanic
    lith[dist_fault_km < 1.2] = 2                     # 2 sedimentary
    intrusions = np.zeros((N, N), bool)
    for _ in range(9):
        cx, cy = rng.integers(10, N - 10), int(fault_row[rng.integers(10, N - 10)] + rng.integers(-28, 28))
        r = rng.uniform(4, 9)
        intrusions |= (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
    lith[intrusions & belt] = 3                       # 3 intrusion
    contact = ndimage.distance_transform_edt(lith != 3) * CELL_KM
    dist_intrusion_km = np.where(lith == 3, 0.0, contact)

    # Magnetics: high over volcanic rock, low over granite, plus noise.
    mag = 0.9 * (lith == 1) - 0.6 * (lith == 0) + 0.2 * (lith == 2) + 0.7 * smooth_field(rng, 4)

    # Where gold forms.
    favour = (2.2 * np.exp(-dist_fault_km / 1.5)
              + 1.2 * np.exp(-dist_intrusion_km / 0.8) * (lith != 3)
              + 0.6 * (lith == 2) + 0.4 * (lith == 1) - 1.5 * (lith == 0)
              + 1.0 * smooth_field(rng, 5))            # unmapped structures: invisible on the maps
    w = np.exp(2.2 * favour)
    w[:8], w[-8:], w[:, :8], w[:, -8:] = 0, 0, 0, 0
    idx = rng.choice(N * N, size=N_DEPOSITS, replace=False, p=(w / w.sum()).ravel())
    dep_row, dep_col = np.divmod(idx, N)
    size = rng.lognormal(0, 0.6, N_DEPOSITS)

    # Till gold: background plus a dispersal train down-ice from every deposit.
    till = rng.lognormal(np.log(4), 0.5, (N, N))      # ppb Au background
    along_e, along_n = ICE_FLOW
    for r, c, s in zip(dep_row, dep_col, size):
        de, dn = (xx - c) * CELL_KM, (yy - r) * CELL_KM
        along = de * along_e + dn * along_n           # km down-ice from the deposit
        across = -de * along_n + dn * along_e
        train = s * 60 * np.exp(-((along - 3.5) / 1.6) ** 2 - (across / 0.7) ** 2) * (along > 0)
        till += train
    till *= rng.lognormal(0, 0.35, (N, N))            # sampling and assay noise

    known = np.zeros(N_DEPOSITS, bool)
    # Prospectors found the deposits that were easiest to see: the larger ones, more often.
    known[rng.choice(N_DEPOSITS, N_KNOWN, replace=False, p=size / size.sum())] = True

    out = Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "layers.npz", lith=lith, dist_fault_km=dist_fault_km,
                        dist_intrusion_km=dist_intrusion_km, mag=mag, till_au_ppb=till)
    pd.DataFrame({"deposit_id": [f"D{i:02d}" for i in range(1, N_DEPOSITS + 1)],
                  "row": dep_row, "col": dep_col, "known": known}) \
        .to_csv(out / "deposits.csv", index=False)
    print(f"grid {N} x {N} cells of {CELL_KM * 1000:.0f} m; deposits {N_DEPOSITS} "
          f"({known.sum()} known, {(~known).sum()} undiscovered)")


if __name__ == "__main__":
    main()
