"""Build three prospectivity maps, plan a 20-hole drill program from each,
and score them against the deposits nobody has found yet.

Run from the repo root after generate.py:  python src/run_targeting.py
Writes docs/results.csv, docs/drill_targets.csv and two charts.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import prospectivity as P  # noqa: E402

HOLES = 20
COST_PER_TARGET = 150_000      # assumption: drill-testing one target, Ontario, all-in


def main():
    layers = dict(np.load("data/raw/layers.npz"))
    deposits = pd.read_csv("data/raw/deposits.csv")
    known, hidden = deposits[deposits.known], deposits[~deposits.known]
    till = layers["till_au_ppb"]

    d_row, d_col = P.estimate_transport(till, known)
    km = np.hypot(d_row, d_col) * P.CELL_KM
    bearing = (np.degrees(np.arctan2(d_col, d_row)) + 360) % 360   # 0 = north, 90 = east
    print(f"Glacial transport estimated from the {len(known)} known deposits: "
          f"{km:.1f} km toward {bearing:.0f} degrees (till is richest that far down-ice)")
    corrected = P.shift(till, d_row, d_col)

    models = {
        "Geology and geophysics only": None,
        "Plus till gold, as sampled": till,
        "Plus till gold, moved back up-ice": corrected,
    }
    rows, maps, plans = [], {}, {}
    for name, t in models.items():
        prob, coefs = P.fit_map(layers, known, t)
        targets = P.pick_targets(prob, HOLES, known)
        found = P.hits(targets, hidden)
        maps[name], plans[name] = prob, targets
        rows.append({
            "model": name,
            "undiscovered_in_top_5pct": round(P.capture(prob, hidden, 0.05), 2),
            "undiscovered_in_top_2pct": round(P.capture(prob, hidden, 0.02), 2),
            "drill_targets": len(targets),
            "discoveries": len(found),
            "cost_per_discovery": round(len(targets) * COST_PER_TARGET / max(len(found), 1)),
            "till_weight": coefs.get("log_till_au", ""),
        })
    res = pd.DataFrame(rows)

    print(f"\n{len(hidden)} undiscovered deposits; {HOLES} drill targets per plan, "
          f"${COST_PER_TARGET:,} each; a hit = target within 500 m of a deposit\n")
    for r in res.itertuples():
        print(f"  {r.model:<36} top 5% of map holds {r.undiscovered_in_top_5pct:.0%} of deposits | "
              f"{r.discoveries:>2} discoveries from {r.drill_targets} targets | "
              f"${r.cost_per_discovery:,.0f} per discovery")

    best = list(models)[-1]
    tg = pd.DataFrame(plans[best], columns=["row", "col"])
    tg.insert(0, "rank", range(1, len(tg) + 1))
    tg["easting_km"] = (tg.col * P.CELL_KM).round(2)
    tg["northing_km"] = (tg.row * P.CELL_KM).round(2)
    tg["probability"] = [round(float(maps[best][r, c]), 3) for r, c in plans[best]]
    hit_ids = P.hits(plans[best], hidden)
    tg["within_500m_of_undiscovered_deposit"] = [bool(P.hits([(r, c)], hidden)) for r, c in plans[best]]

    Path("docs/images").mkdir(parents=True, exist_ok=True)
    res.to_csv("docs/results.csv", index=False)
    tg.to_csv("docs/drill_targets.csv", index=False)
    charts(layers, deposits, maps, plans, (d_row, d_col), hidden)
    print(f"\nWrote docs/results.csv, docs/drill_targets.csv ({len(hit_ids)} hits) and docs/images/*.png")


def charts(layers, deposits, maps, plans, shift_rc, hidden):
    extent = [0, layers["lith"].shape[1] * P.CELL_KM, 0, layers["lith"].shape[0] * P.CELL_KM]
    known, hid = deposits[deposits.known], deposits[~deposits.known]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5), sharey=True)
    for ax, (name, prob) in zip(axes, maps.items()):
        ax.imshow(np.log10(prob + 1e-6), origin="lower", extent=extent, cmap="viridis")
        ax.scatter(known.col * P.CELL_KM, known.row * P.CELL_KM, s=14, c="white", edgecolor="k", lw=0.5,
                   label="Known deposit")
        ax.scatter(hid.col * P.CELL_KM, hid.row * P.CELL_KM, s=22, marker="*", c="#ff4d4f",
                   label="Undiscovered deposit")
        t = np.array(plans[name])
        ax.scatter(t[:, 1] * P.CELL_KM, t[:, 0] * P.CELL_KM, s=55, facecolor="none", edgecolor="black",
                   lw=1.6, label="Drill target")
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_xlabel("Easting, km")
    axes[0].set_ylabel("Northing, km")
    axes[0].legend(fontsize=7, loc="lower left", framealpha=0.85)
    dr, dc = shift_rc
    axes[1].annotate("", xy=(40 + dc * P.CELL_KM, 45 + dr * P.CELL_KM), xytext=(40, 45),
                     arrowprops=dict(arrowstyle="->", color="white", lw=2))
    axes[1].text(37, 46, "ice flow", color="white", fontsize=8)
    fig.suptitle("Prospectivity maps (brighter = more likely). Correcting for ice flow puts targets on the deposits",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    fig.savefig("docs/images/prospectivity_maps.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    shares = np.linspace(0.001, 0.2, 80)
    colors = ["#8c959f", "#d1242f", "#1f6feb"]
    for (name, prob), col in zip(maps.items(), colors):
        ax.plot(shares * 100, [100 * P.capture(prob, hidden, s) for s in shares], color=col, lw=2, label=name)
    ax.set_xlabel("Share of the property searched, highest probability first (%)")
    ax.set_ylabel("Undiscovered deposits captured (%)")
    ax.set_title("The corrected map finds more deposits in less ground", loc="left")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("docs/images/capture_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
