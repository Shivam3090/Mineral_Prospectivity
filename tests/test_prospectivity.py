import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import prospectivity as P  # noqa: E402


def deposits(points):
    return pd.DataFrame({"deposit_id": [f"D{i}" for i in range(len(points))],
                         "row": [p[0] for p in points], "col": [p[1] for p in points]})


def test_shift_reads_value_from_offset_cell():
    g = np.arange(25, dtype=float).reshape(5, 5)
    s = P.shift(g, 1, 2)
    assert s[0, 0] == g[1, 2]
    assert s[4, 4] == np.median(g)     # off the edge -> median fill


def test_estimate_transport_recovers_known_offset():
    rng = np.random.default_rng(0)
    till = rng.lognormal(1, 0.2, (80, 80))
    known = deposits([(30, 30), (50, 20), (20, 60), (60, 60)])
    for r, c in zip(known.row, known.col):
        till[r - 6, c - 3] = 500.0     # anomaly 6 rows south and 3 cols west of each deposit
    assert P.estimate_transport(till, known, max_cells=10) == (-6, -3)


def test_targets_keep_minimum_spacing_and_skip_known_deposits():
    prob = np.zeros((40, 40))
    prob[10, 10], prob[10, 11], prob[30, 30] = 0.9, 0.8, 0.7
    known = deposits([(30, 30)])
    t = P.pick_targets(prob, 3, known, min_sep_cells=4, exclude_cells=2)
    assert t[0] == (10, 10)
    assert (10, 11) not in t           # too close to the first target
    assert (30, 30) not in t           # already a known deposit


def test_hits_counts_each_deposit_once():
    hidden = deposits([(5, 5)])
    assert P.hits([(5, 6), (6, 5)], hidden) == {"D0"}
    assert P.hits([(9, 9)], hidden) == set()


def test_capture_share():
    prob = np.arange(100, dtype=float).reshape(10, 10)
    hidden = deposits([(9, 9), (0, 0)])
    assert P.capture(prob, hidden, 0.05) == 0.5
