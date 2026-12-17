# Decision memo: where to drill the 20-target program

**To:** VP Exploration · **From:** Shivam Joshi, Analytics · **Data:** synthetic 50 × 50 km property, Ontario greenstone belt (portfolio case study)

## Recommendation

Drill the 20 targets from the **ice-flow-corrected map** (`docs/drill_targets.csv`). Do not target till anomalies where they were sampled.

| Plan | Discoveries expected from 20 targets | Cost per discovery |
|---|---|---|
| Geology and geophysics only | 4 | $750,000 |
| Till anomalies as sampled | 2 | $1,500,000 |
| **Till moved back up-ice** | **7** | **$428,571** |

The same $3M budget is expected to find **7 new deposits instead of 2**.

## Why

Glaciers flowing from the north-northeast picked up gold at each deposit and dropped it 2-6 km to the south-southwest. Our till anomalies therefore sit down-ice of the gold, not on it. Measured from the 35 deposits we already know, the till is richest **3.5 km toward 210°**. Moving the till map back by that distance lines the anomalies up with the bedrock source. On the corrected map, the top 5% of the property contains 96% of the deposits we haven't found yet.

## Risks

- **Ice-flow history.** We assumed one flow direction. Confirm it against striation measurements and the Ontario Geological Survey's ice-flow maps before finalising targets.
- **Model bias.** The model learned from deposits that were easy to find. Reserve 3 of the 20 targets for high-scoring ground far from known deposits.
- **Drill depth.** A target is a 250 m cell; each needs a follow-up ground survey to set the hole collar and angle.

## Next steps

1. Field-check the 20 targets with prospecting and a short ground magnetic survey.
2. Drill in two phases of 10, and refit the model after phase 1 using the new results.
3. Track hit rate and cost per discovery against this memo.
