# Mineral Prospectivity: Correcting Till Geochemistry for Glacial Transport

**Portfolio case study, synthetic data.** A junior explorer holds a 50 × 50 km property in an Ontario greenstone belt and can afford **20 drill targets** (about $150,000 each). Till sampling shows gold anomalies, but glaciers carried that gold **3.5 km to the south-southwest** before dropping it. Following the anomalies as sampled makes targeting *worse*. Moving them back up-ice first **finds 7 of 25 undiscovered deposits instead of 2**, at **$429,000 per discovery instead of $1.5M**.

**Stack:** Python · NumPy · SciPy · scikit-learn (logistic regression) · pytest · Matplotlib

![Prospectivity maps](docs/images/prospectivity_maps.png)

## The answer

The property has 60 gold deposits: 35 already known (used to train the model) and 25 undiscovered (used only to score it).

| Model | Undiscovered deposits in the top 5% of the map | Discoveries from 20 targets | Cost per discovery |
|---|---|---|---|
| Geology and geophysics only | 64% | 4 | $750,000 |
| Plus till gold, as sampled | 60% | 2 | $1,500,000 |
| **Plus till gold, moved back up-ice** | **96%** | **7** | **$428,571** |

- **Raw till misleads.** Its anomalies sit 2-6 km down-ice of the gold, so adding it as sampled gives the model a signal that points at empty ground. It does no better than geology alone, and the drill plan finds fewer deposits.
- **The correction is estimated, not assumed.** Trying every offset, the till is richest **3.5 km toward 210°** from the known deposits, matching ice flow from the north-northeast. Only known deposits are used, never the undiscovered ones.
- **Corrected till becomes the strongest evidence** in the model (standardized weight 2.8, against 0.19 for till as sampled), ahead of rock type.

![Capture curve](docs/images/capture_curve.png)

## How it works

```
src/generate.py        200 x 200 grid of 250 m cells: rock types, main fault, granite intrusions,
                       magnetics, till gold with glacial dispersal trains, and 60 deposits
src/prospectivity.py   evidence layers, logistic regression, transport estimate, drill-target picking
src/run_targeting.py   three models, three drill plans, scoring against undiscovered deposits
```

- **Evidence layers:** closeness to the main fault, closeness to intrusion edges, rock type, magnetics and (optionally) log till gold.
- **Model:** logistic regression with balanced class weights; cells on or next to a known deposit are positives.
- **Transport correction:** for each offset (up to 6 km in any direction), measure average till gold at that offset from the known deposits; keep the richest. Then read every cell's till value from that far down-ice.
- **Drill plan:** highest probability first, targets at least 1 km apart, skipping ground within 500 m of known deposits. A hit is a target within 500 m of an undiscovered deposit.

`docs/drill_targets.csv` lists the 20 recommended targets with coordinates and probability.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt

python src/generate.py            # data/raw/
python -m pytest -q               # 5 tests
python src/run_targeting.py       # results, drill targets, charts (a few seconds)
```

## Limits

- The property is synthetic, and the generator contains the true ice-flow direction. On real ground, the estimate should be checked against mapped glacial striations and the regional ice-flow record (Ontario Geological Survey).
- One straight-line transport vector is assumed. Real ice-flow history in Ontario has several phases, and dispersal trains can bend.
- Known deposits are biased toward larger, more visible ones. The model learns that bias too.
- In real work, the model would be checked with spatial cross-validation (holding out whole blocks of the map), since nearby cells are not independent.
