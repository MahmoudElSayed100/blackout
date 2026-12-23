# The model, and what is invented

Everything below is in [`blackout/grid.py`](../blackout/grid.py), [`blackout/data.py`](../blackout/data.py) and [`blackout/scenario.py`](../blackout/scenario.py).

## What is real

| Input | Source |
|---|---|
| Demand, nuclear, wind, solar, bioenergy and hydro of 12 regions, every half hour | RTE, éCO2mix regional data |
| Day-ahead demand forecast, so the forecast errors are RTE's own | RTE, éCO2mix national data |
| Energy taken from reservoirs on that day: it is the water you get | RTE, éCO2mix national data |

Both sets are published on [ODRÉ](https://odre.opendatasoft.com/) under the [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/). They were downloaded on 23 December 2026 and cover January 2013 to October 2026. Corsica is not in the regional data.

Of 5,052 days, 4,906 are complete and plausible. **844 are hard**: the power needed from controllable sources passes 15 GW, or 6 GW from June to August. Only those are used.

| Split | Years | Days | Used for |
|---|---|---|---|
| Train | 2013 to 2020 | 475 | learning |
| Validation | 2021 | 82 | choosing settings, the planner's margin, and which agent is published |
| Test | 2022 to 2026 | 287 | the published results |

The test years include the winter of 2022, when much of France's nuclear fleet was offline. They are harder than the training years.

## What is simplified or invented

- **The network.** 23 links join neighbouring regions. Each stands for every line between them. Their resistance to flow grows with distance. Their limits are 20% above the 99.9th percentile of the flows that regional balances of 2013 to 2020 would have caused in this same small network. This is not RTE's topology.
- **Run-of-river hydro.** The regional data has one hydro figure, so each region gets the national share of run-of-river.
- **Capacities.** Rounded from the highest values in the data, and placed by hand. That includes the test years, so the size of the fleet is not blind to them. It is the same for every method. Storage holds 24 GWh and returns 80%.
- **Speeds.** Gas needs about 4 hours from zero to full, imports 3.5 hours, hydro and storage about one. Real plants are often faster. The slower values make planning matter.
- **Events.** Cold snaps, wind drops, link failures and heatwaves are drawn at random. Cold is announced 4 hours ahead, heat at 06:00, the other two never.
- **Wind and solar forecasts.** The open data has none, so a slow random error is added to the real curve.
- **Money and CO₂.** Chosen round numbers: gas €95/MWh and 0.45 t, imports €115 and 0.30 t, hydro €25, emergency reserve €400 and 0.70 t, surplus sold at €35, carbon €80 per tonne, a switching action €20,000. A megawatt-hour not delivered counts €10,000. These are not market prices, and rankings can change with them.
- **Homes.** 1 MW is counted as 1,000 homes. Demand also includes factories and trains, so "homes dark" is a way to picture a number, not a forecast.

## One half hour

1. Switch orders are applied: one link and one planned cut at most.
2. Levers move toward their targets at limited speed.
3. Every island of connected regions is balanced. Short of power: storage stops filling, then the 3 GW reserve starts, then homes go dark evenly across the island. Too much power: exports, then wind and sun are turned down, then the rest.
4. A DC power flow gives the load of each link.
5. A link above 140% trips at once. A link above 100% for a third half hour in a row trips too. Tripped links are out for 3 hours. If anything tripped, go back to 3.

There is no voltage, no frequency, no losses and no market.

## The agent

A multilayer perceptron, 2 layers of 192, reads 153 numbers: time, levers, water and storage, the 8-hour forecast for north and south, the latest balance of each region, the state of each link, planned cuts and announced events. It returns six lever moves, a score for each link switch and a score for each planned cut.

It is trained with PPO on 1,024 days per iteration for 600 iterations. The reward is minus the bill, compressed above €16 M per half hour so that one collapse does not drown the rest. All settings are in [`runs/main/seed*/config.json`](../runs/main), with the log of each run beside them.

The settings came from three short trials (300 iterations planned, stopped early) compared on the validation year.

**Safety check.** Before an action is applied, the simulator plays it for one half hour using the latest measurements. If a link would trip, it is compared with the same levers and no switching, and with the hand-written rule. The one with the fewest trips is used. Stricter checks, which also stepped in for overloads and shortages, did worse on the validation year because they handed the grid to the rule too often.

## The optimiser

A linear programme over the next 8 hours, solved again every half hour with HiGHS. It knows the network equations and the forecast **by region**; the agent and the player get the forecast by zone. It plans for 1 GW more than the forecast, a margin chosen on 2021. It can order planned cuts, but it does not consider switching links.

**Which half hour is which.** An order given at half hour t acts on t. The latest measurement is from t - 1 and the forecast starts at t + 1, so the planner takes the present as the mean of the two. An earlier, unpublished version used the forecast for t + 1 as if it were t. On 2021 the average bill in € M was:

| Margin (GW) | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|
| Out of step | 89.2 | 78.5 | 66.4 | 62.2 | 60.3 | **59.1** | 62.3 |
| In step | 52.0 | 56.2 | **50.7** | 51.1 | 54.5 | 60.0 | 66.0 |

`scripts/tune_optimiser.py` prints these rows (`--first` for the upper one). The agent learned from the forecast as it is, and the rule looks at t + 1 to t + 3 on purpose, because its levers are slow. Neither was changed.

"Planner with the AI's forecast" gets north and south only. It starts from the latest balance of each region, which the agent also sees, and spreads each zone's expected change over its regions by demand. If no solver finds a plan, the levers are held; the number of times is in `results.json` (`no_plan_found`, zero in the published run).
