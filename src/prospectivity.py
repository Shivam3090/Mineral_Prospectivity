"""Prospectivity model, glacial-transport correction and drill-target selection."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CELL_KM = 0.25


def evidence(layers, till=None):
    """Turn map layers into one row of evidence per cell."""
    cols = {
        "near_fault": np.exp(-layers["dist_fault_km"] / 1.5),
        "near_intrusion": np.exp(-layers["dist_intrusion_km"] / 0.8) * (layers["lith"] != 3),
        "volcanic": (layers["lith"] == 1).astype(float),
        "sedimentary": (layers["lith"] == 2).astype(float),
        "granite": (layers["lith"] == 0).astype(float),
        "magnetics": layers["mag"],
    }
    if till is not None:
        cols["log_till_au"] = np.log(till)
    names = list(cols)
    X = np.stack([cols[n].ravel() for n in names], axis=1)
    return X, names


def training_labels(shape, rows, cols, radius=1):
    """Cells on or next to a known deposit are positives; every other cell is background."""
    y = np.zeros(shape, int)
    for r, c in zip(rows, cols):
        y[max(0, r - radius):r + radius + 1, max(0, c - radius):c + radius + 1] = 1
    return y.ravel()


def fit_map(layers, known, till=None):
    X, names = evidence(layers, till)
    y = training_labels(layers["lith"].shape, known.row, known.col)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    model.fit(X, y)
    prob = model.predict_proba(X)[:, 1].reshape(layers["lith"].shape)
    coefs = dict(zip(names, model[-1].coef_[0].round(2)))
    return prob, coefs


def shift(grid, d_row, d_col):
    """Value of `grid` at (row + d_row, col + d_col), edges filled with the median."""
    out = np.full_like(grid, np.median(grid))
    n = grid.shape[0]
    r0, r1 = max(0, -d_row), min(n, n - d_row)
    c0, c1 = max(0, -d_col), min(n, n - d_col)
    out[r0:r1, c0:c1] = grid[r0 + d_row:r1 + d_row, c0 + d_col:c1 + d_col]
    return out


def estimate_transport(till, known, max_cells=24):
    """Find how far, and which way, the ice moved the till.
    Try every offset; keep the one where the till just down-ice of the KNOWN
    deposits is richest. Uses only known deposits, never the undiscovered ones."""
    logt = np.log(till)
    best, best_val = (0, 0), -np.inf
    for dr in range(-max_cells, max_cells + 1):
        for dc in range(-max_cells, max_cells + 1):
            r, c = known.row + dr, known.col + dc
            ok = (r >= 0) & (r < till.shape[0]) & (c >= 0) & (c < till.shape[1])
            if ok.sum() < 0.8 * len(known):
                continue
            val = logt[r[ok], c[ok]].mean()
            if val > best_val:
                best, best_val = (dr, dc), val
    return best


def pick_targets(prob, n, known, min_sep_cells=4, exclude_cells=2):
    """Greedy drill program: highest probability first, at least 1 km apart,
    skipping ground within 500 m of deposits that are already known."""
    p = prob.copy()
    for r, c in zip(known.row, known.col):
        p[max(0, r - exclude_cells):r + exclude_cells + 1, max(0, c - exclude_cells):c + exclude_cells + 1] = -1
    targets = []
    for _ in range(n):
        r, c = np.unravel_index(np.argmax(p), p.shape)
        if p[r, c] < 0:
            break
        targets.append((int(r), int(c)))
        p[max(0, r - min_sep_cells):r + min_sep_cells + 1, max(0, c - min_sep_cells):c + min_sep_cells + 1] = -1
    return targets


def hits(targets, hidden, radius_cells=2):
    """Undiscovered deposits with a drill target within `radius_cells` (500 m)."""
    found = set()
    for r, c in targets:
        for d in hidden.itertuples():
            if abs(d.row - r) <= radius_cells and abs(d.col - c) <= radius_cells:
                found.add(d.deposit_id)
    return found


def capture(prob, hidden, top_share):
    """Share of undiscovered deposits that sit inside the top `top_share` of the map."""
    cut = np.quantile(prob, 1 - top_share)
    return float(np.mean(prob[hidden.row, hidden.col] >= cut))
