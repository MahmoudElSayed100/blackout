# Blackout

**Keep France's lights on for one hard day. Then watch an AI try the same day.**

[Play it](https://elsayed.engineer/blackout/) · [How the model works](docs/MODEL.md) · [Full results](results.json)

![A day in the control room, replayed next to the AI](docs/demo.gif)

*14 December 2022, with the hand-written rule at the levers instead of a person. A day the AI handles well; [others it does not](#is-the-ai-any-good).*

You run a simplified French power grid through a real winter evening or summer heatwave in about 90 seconds: gas, imports, dams, storage, and the switches of 23 links. Links overheat, trip, and pull others down with them. Then an agent trained with reinforcement learning gets the same day, the same levers and the same forecast, and both runs are replayed side by side.

Everything runs in the browser. There is no server and no key.

## Is the AI any good?

**Better than a hand-written rule, worse than a classic planner.** An optimiser that knows the physics has a lower bill than the AI on 92% of the test days, and costs about half as much on average (€48 M a day against €103 M). The AI beats the rule on 91% of the days. About half of the AI's average comes from five days in one cold week, when it collapsed. The planner also wins without them: €45 M against €54 M.

Tested on 287 hard days from 2022 to 2026 that were never used for training or tuning:

<!-- results:start -->
| Method | Total bill per day | 95% interval | Not delivered per day | Days without a blackout | Worst 5% of days | CO₂ per day |
|---|---|---|---|---|---|---|
| Planner (optimiser) | €48 M | 40 to 59 | 1.20 GWh | 90% | 21.1 GWh | 111 kt |
| Planner with the AI's forecast | €52 M | 40 to 69 | 1.60 GWh | 90% | 28.8 GWh | 112 kt |
| AI alone | €99 M | 48 to 191 | 6.05 GWh | 78% | 111.4 GWh | 114 kt |
| **AI with safety check** | €103 M | 47 to 212 | 6.48 GWh | 78% | 122.2 GWh | 114 kt |
| Hand-written rule | €145 M | 89 to 219 | 10.28 GWh | 56% | 126.4 GWh | 111 kt |
| All levers to the maximum | €161 M | 106 to 251 | 8.49 GWh | 82% | 125.5 GWh | 234 kt |
| Do nothing | €405 M | 346 to 472 | 35.65 GWh | 9% | 159.0 GWh | 123 kt |
<!-- results:end -->

![Average bill per method](docs/results.svg)

The bill is running cost, plus €80 per tonne of CO₂, plus €10,000 per megawatt-hour not delivered. The interval resamples whole weeks, because neighbouring days are alike. The planner solves equations every half hour and is given the exact physics; the agent had to learn it by trial. The planner also gets the forecast region by region. The second row takes that advantage away, and it still wins on 92% of the days.

What the tests showed:

- **It breaks outside its experience.** From 21 to 25 January 2023 the south-west lacked more power than on any training day (up to 8.6 GW on average over the day, against 6.4 GW at most in training). These five days cause 76% of its lost supply. The agent helped to cause the collapse: on 21 January it cut imports and southern gas and ran storage at full power, and most storage sits in Rhône-Alpes, behind links that were almost full. They tripped before dawn. Leaving every lever alone would have kept all lights on; the agent lost 269 GWh.
- **New failures hurt it.** When a link that never failed in training fails, it loses 17.5 GWh a day on average, against 3.7 for the planner. For familiar links it is 0.98 against 0.81.
- **It hardly ever switches a link**, although it can: once in 287 days. It learned to work with production alone.
- **The safety check is not a safety net.** It lowered the average bill for three of the four agents, but raised it for the public one. It looks half an hour ahead, and a collapse builds over hours.
- **The public agent is not the luckiest one.** It was chosen on 2021 data, before the test. On the test days it is the worst of the four (€103 M, the others €81 M to €85 M). All four lose to the planner on average.
- **Full power is no answer.** All levers to the maximum has a blackout on fewer days than the AI (18% against 22%), but it loses more power when it fails, and costs €161 M a day.
- **The size of the gap is uncertain, its direction is not.** The AI costs €55 M a day more than the planner, with an interval from 5 to 152, because a few days drive it.

**A correction.** In the first scoring the planner read its forecast half an hour out of step, which made it look worse than it is (€59 M) and made the AI look better than the planner on most days. A review found it. The timing was fixed, the planner's margin was chosen again on 2021, and everything was scored again. The agents did not change. Tests now check that every method reads the right half hour.

Each of the 287 days can be played on the site, so every number in the table can be replayed.

## How it works

```mermaid
flowchart LR
  A[RTE open data<br>12 regions, 2013 to 2026] --> B[844 hard days]
  B --> C[Scenarios<br>cold, wind drop, failed link, heat]
  C --> D[Simulator, numpy<br>balance, DC power flow, cascades]
  D --> E[PPO training, JAX<br>4 seeds, days of 2013 to 2020]
  D --> F[Baselines<br>nothing, full power, rule, planner]
  E --> G[Test on 2022 to 2026]
  F --> G
  E -- weights --> H[Browser, TypeScript<br>same simulator, same agent]
  D -. fixtures, equal to 1e-6 .-> H
```

1. **Real days.** Demand and production by region come from RTE's open data. Trouble is added on top.
2. **A small grid.** Power spreads over the links by a standard approximation (DC power flow). Overloaded links trip, their power moves elsewhere, and more may trip. Cascades are never scripted.
3. **The agent.** A small neural network trained with PPO. It sees what the player sees. It maximises a score and has no understanding of electricity.
4. **The safety check.** Before an action is applied, the simulator plays it for half an hour. If a link would trip, a safer action is used. The table shows the agent with and without it.
5. **The review.** "Last good chance" and the other moments come from running the day again from that moment with the AI in charge.

## Run it

```bash
pip install -e ".[dev]" && pytest -q                       # simulator, baselines, agent
cd web && npm ci && npm run dev                            # the game, on localhost
cd .. && python -m blackout.evaluate                       # every number above, a few minutes
```

To train again from nothing (about an hour on 4 cores), run `scripts/reproduce.sh`. It downloads the data, builds the days, trains the four agents and evaluates them. Configs, seeds and logs of the published runs are in [`runs/main`](runs/main).

## Decisions worth explaining

- **Two simulators, held together by tests.** Training needs thousands of days at once, and the browser needs one day without a server. The Python and TypeScript versions share one constants file, and a test repeats 30 days step by step, including random switching that causes long cascades.
- **A strong opponent.** Beating "do nothing" proves little, so the agent is measured against a rule and an optimiser with a safety margin tuned on validation data.
- **Later years as the test.** Random splits would put neighbouring days on both sides. Training stops in 2020 and testing starts in 2022.
- **Failures it never saw.** Five links never fail in training. Results for them are reported separately.
- **No peeking.** A test changes the future of a day and checks that no method's orders move, the planner's included.

## Limits

- This is not RTE's network. The 23 links and their limits are invented from regional flows, and prices are round numbers. [MODEL.md](docs/MODEL.md) lists what is real and what is not.
- No voltage, frequency, losses or market. Nothing here says how the real grid would behave or whether such an agent should run one.
- The ranking depends on the price put on lost supply.
- The optimiser does not consider switching links, so it is strong but not the best possible.

## What came before

RTE has run the [Learning to Run a Power Network](https://arxiv.org/abs/2103.03104) competitions since 2019 ([the first](https://arxiv.org/abs/1912.04211) on an earlier simulator, pypownet; now on its open simulator [Grid2Op](https://github.com/Grid2op/grid2op)), with far more realistic grids, and [Grid2Game](https://grid2game.readthedocs.io/en/latest/play_the_game.html) lets people operate them by hand. Neither the idea nor the learning method is new here. This project adds a small grid made from open French data, a game anyone can play in 90 seconds, a like-for-like comparison with a rule and an optimiser, and a replay that explains differences by running the day again.

## Credits

- Data: [RTE, éCO2mix](https://odre.opendatasoft.com/explore/dataset/eco2mix-regional-cons-def/), through ODRÉ, Licence Ouverte 2.0. Downloaded 23 December 2026, changed as described in MODEL.md.
- Outlines: IGN Admin Express, Licence Ouverte, through [france-geojson](https://github.com/gregoiredavid/france-geojson).
- Fonts: Space Grotesk and JetBrains Mono (SIL Open Font License). Smooth scrolling: [Lenis](https://github.com/darkroomengineering/lenis) (MIT).
- Code: MIT, see [LICENSE](LICENSE).

An independent project. RTE has not reviewed or endorsed it.
