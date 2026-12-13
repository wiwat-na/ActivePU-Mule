import json
T={}
T[1]="""Table 1. Coverage of the elements of the setting (✓ modelled, ◐ partly, – absent).

| Study | Active selection | PU learner | Learns from cleared outcomes | Delayed feedback | Analyst error | Budget per period | Graph |
|---|---|---|---|---|---|---|---|
| Lorenz et al. (2020) | ✓ | – | ◐ (labels are fully PN) | – | – | ✓ | – |
| Barata et al. (2021) | ✓ | – | ◐ (labels are fully PN) | – | – | ✓ | – |
| Sakai et al. (2017) | – | ✓ | ◐ (given negatives, PNU) | – | – | – | – |
| Perini et al. (2020) | ✓ | ✓ | – | – | – | – | – |
| Castellani et al. (2022); Pham et al. (2022) | ✓ | – | – | ✓ | – | ✓ | – |
| Revelas et al. (2025) | ✓ | – | – | – | – | ✓ | – |
| Aljundi et al. (2026), C²AL | ✓ | – | – | – | ◐ | ✓ | ✓ |
| Oni (2026) | – | ✓ | – | ✓ | – | ✓ | – |
| Deng (2026) | – | – | – | ✓ | – | ✓ | – |
| Mansouri et al. (2026) | ✓ | ✓ | – | – | – | – | – |
| This work | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |"""
T[2]="""Table 2. Simulator parameters (defaults fixed before any test-window run).

| Parameter | Default | Sensitivity range |
|---|---|---|
| Budget ratio κ (B = κ·M / T, M = mules appearing in the window) | 0.5 | 0.25, 1, 2 |
| Mean delay D (rounds) | 3 | 0, 1, 7 |
| Analyst miss rate β | 0.1 | 0, 0.3 |
| False-alarm rate α | 0.005 | – |
| External reporting rate ρ | 0.1 | – |
| Cool-down after clearance c (rounds) | 5 | – |
| Hold-out share (never investigable; used for AP) | 20% | – |"""
T[3]="""Table 3. Datasets. "Mules" are positives as defined in the simulator; rounds are selection rounds.

| Dataset | Unit | Positive ("mule") | Accounts / nodes | Positives | Round | Rounds | Dev rounds | Test rounds |
|---|---|---|---|---|---|---|---|---|
| PaySim (Lopez-Rojas et al., 2016) | Customer account | Receives ≥ 1 fraudulent transfer or cash-out | 571,961 receivers (4.78M total) | 8,169 | 1 day | 31 | 1–9 | 10–30 |
| AMLworld HI-Small (Altman et al., 2023) | Bank account | Receives ≥ 1 laundering transaction | 284,342 receivers (422,694 total) | 3,748 | 12 h | 22 | 1–7 | 8–21 |
| AMLworld LI-Small (Altman et al., 2023) | Bank account | as above | 388,159 receivers (576,772 total) | 3,237 | 12 h | 22 | 1–7 | 8–21 |
| Elliptic (Weber et al., 2019) | Bitcoin transaction | Labelled illicit | 46,564 labelled (203,769 total) | 4,545 | 1 time step | 49 | 1–16 | 17–48 |"""
T[8]="""Table 8. Standard-learner ablations: mules detected under one-factor changes (mean of 5 seeds). Default: D = 3, β = 0.1, κ = 0.5.

| Setting | HI-Small PAX | HI-Small risk-only | HI-Small uncertainty | Elliptic PAX | Elliptic risk-only | Elliptic uncertainty |
|---|---|---|---|---|---|---|
| Default | 155.2 | 150.2 | 18.2 | 1,016.6 | 1,015.0 | 682.6 |
| Delay D = 0 | 209.2 | 216.4 | 17.6 | 1,100.8 | 1,107.6 | 483.6 |
| Delay D = 1 | 203.0 | 210.4 | 21.6 | 1,081.4 | 1,086.0 | 541.8 |
| Delay D = 7 | 92.0 | 91.0 | 22.4 | 878.4 | 878.8 | 710.4 |
| Miss rate β = 0 | 172.6 | 166.8 | 18.2 | 1,136.0 | 1,131.2 | 741.2 |
| Miss rate β = 0.3 | 113.6 | 117.0 | 15.6 | 799.4 | 800.2 | 571.8 |
| Budget κ = 0.25 | 98.4 | 105.6 | 11.4 | 510.2 | 507.0 | 390.4 |
| Budget κ = 1 | 222.8 | 219.6 | 36.6 | 1,951.0 | 1,977.4 | 1,165.8 |
| Budget κ = 2 | 333.6 | 327.4 | 64.8 | 2,905.8 | 2,947.4 | 2,093.4 |
| Graph weight λ = 0.5 | 35.6 | – | – | 1,020.0 | – | – |
| Exploration share ε = 0.5 | 145.8 | – | – | 1,007.8 | – | – |
| Global exploration band | 153.4 | – | – | 839.4 | – | – |
| Cleared outcomes as negatives | 234.2 | 235.6 | – | 1,014.0 | 1,019.6 | – |
| Naive learner (unlabeled = negative) | 193.6 | 183.4 | – | 1,000.6 | 1,006.8 | – |"""
json.dump(T,open("results/tables_static.json","w"))
