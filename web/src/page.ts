// Results, explanation and context. Numbers come from results.json, which blackout/evaluate.py writes.
import { date, euros } from "./words";

interface Row { bill: number; bill_low: number; bill_high: number; dark: number; clean_days: number; worst_5_percent: number; worst_day: number; cost: number; co2: number; supplied: number }
interface Report {
  test: { days: number; first: string; last: string }; methods: Record<string, Row>; published_seed: number;
  seeds: { seed: number; stepped_in: number; agent: Row; checked: Row }[];
  versus: Record<string, { gap: number; low: number; high: number; wins: number; less_dark: number; more_dark: number }>;
  parts: Record<string, { days: number } & Record<string, { bill: number; dark: number }>>;
  five_worst_share: number; without_five_worst: Record<string, number>; orders_per_day: { links: number; cuts: number };
  worst: ({ id: string } & Record<string, number>)[];
}
const NAMES: Record<string, string> = { nothing: "Do nothing", all_up: "All levers to the maximum", rule: "Hand-written rule", optimiser: "Planner (optimiser)", agent: "AI alone", checked: "AI with safety check", optimiser_zone: "Planner with the AI's forecast" };
const M = (x: number) => (x / 1e6).toFixed(0);

function headline(r: Report): string {
  const o = r.versus.optimiser, ai = r.methods.checked.bill, plan = r.methods.optimiser.bill, share = (x: number) => `${Math.round(x * 100)}% of the days`, days = share(o.wins);
  if (ai <= plan) return `The AI has a lower bill than the planner on ${days}, and on average.`;
  if (o.wins <= 0.5) return `A classic planner beats the AI on average and on ${share(1 - o.wins)}. The AI beats a hand-written rule on ${share(r.versus.rule.wins)}.`;
  return `On ${days} the AI is cheaper than the planner. But when it fails, it fails badly: five days cause ${Math.round(r.five_worst_share * 100)}% of its losses, and on average the planner wins.`;
}

function numbers(r: Report, play: (id: string) => void) {
  const box = document.querySelector<HTMLElement>("#numbers")!, order = ["optimiser", "optimiser_zone", "agent", "checked", "rule", "all_up", "nothing"], top = Math.max(...order.filter((m) => m !== "nothing").map((m) => r.methods[m].bill_high)) * 1.12;
  const seen = r.parts.link_seen, fresh = r.parts.link_new, bills = r.seeds.map((s) => s.checked.bill);
  box.innerHTML = `
    <p class="headline">${headline(r)}</p>
    <div class="k-window" data-k-reveal><header>average total bill per day, ${r.test.days} hard days from ${r.test.first.slice(0, 4)} to ${r.test.last.slice(0, 4)}, lower is better</header>
      <div class="bars">${order.map((m) => { const x = r.methods[m], over = x.bill > top; return `<div class="row ${m}"><span>${NAMES[m]}</span><div class="lane"><i style="width:${Math.min(x.bill / top, 1) * 100}%"></i>${over ? "" : `<em style="left:${(x.bill_low / top) * 100}%;width:${((x.bill_high - x.bill_low) / top) * 100}%"></em>`}</div><b>€${M(x.bill)} M${over ? " →" : ""}</b></div>`; }).join("")}
      <p class="fine">Thin line: 95% interval, resampling whole weeks. "Do nothing" runs off the chart. The planner solves equations every half hour and is given the exact physics; the AI had to learn it by trial. It wins even with only the forecast the AI gets.</p></div></div>
    <div class="scroll"><table class="big"><caption class="k-sr">Results by method</caption><thead><tr><th scope="col">Method</th><th scope="col">Days without a blackout</th><th scope="col">Lost per day</th><th scope="col">Lost on the worst 5% of days</th><th scope="col">Running cost</th><th scope="col">CO₂</th></tr></thead>
      <tbody>${order.map((m) => { const x = r.methods[m]; return `<tr><th scope="row">${NAMES[m]}</th><td>${Math.round(x.clean_days * 100)}%</td><td>${x.dark.toFixed(2)} GWh</td><td>${x.worst_5_percent.toFixed(1)} GWh</td><td>${euros(x.cost)}</td><td>${Math.round(x.co2 / 1000)} kt</td></tr>`; }).join("")}</tbody></table></div>
    <div class="k-grid findings">
      <div class="k-card" data-k-reveal><h3>Where the AI collapses</h3><p>Its five darkest days are one cold week. The south-west lacked more power than on any day it trained on, and the AI made it worse. On 21 January it cut imports and ran storage at full power, mostly from Rhône-Alpes, into links that were almost full. Doing nothing would have kept every light on that day. Without these five days the AI costs €${M(r.without_five_worst.checked)} M a day and the planner €${M(r.without_five_worst.optimiser)} M. Play them:</p><p class="k-chips">${r.worst.map((w) => `<button class="k-chip" data-day="${w.id}">${date(w.id, false)}: ${w.checked.toFixed(1)} GWh</button>`).join("")}</p></div>
      <div class="k-card" data-k-reveal><h3>Failures it never trained on</h3><p>Five of the 23 links never failed in training. When one of them fails, the AI loses ${fresh.checked.dark.toFixed(2)} GWh a day over ${fresh.days} days (planner ${fresh.optimiser.dark.toFixed(2)}, rule ${fresh.rule.dark.toFixed(2)}). When a familiar link fails: ${seen.checked.dark.toFixed(2)} GWh (planner ${seen.optimiser.dark.toFixed(2)}, rule ${seen.rule.dark.toFixed(2)}).</p></div>
      <div class="k-card" data-k-reveal><h3>Luck of the training run</h3><p>${["No","One","Two","Three","Four","Five"][r.seeds.length] ?? r.seeds.length} agents were trained with different random seeds. Their average bills are ${bills.map((b) => `€${M(b)} M`).join(", ")}. The public one was picked on 2021 data, before looking at the test days. Another one would have scored better${bills.every((b) => b > r.methods.optimiser.bill) ? ", but none beats the planner on average" : ""}.</p></div>
      <div class="k-card" data-k-reveal><h3>What it did not learn</h3><p>It could switch links to steer power, as grid operators do. In ${r.test.days} test days it gave ${Math.round(r.orders_per_day.links * r.test.days) || "no"} such order${Math.round(r.orders_per_day.links * r.test.days) > 1 ? "s" : ""}, and works with production alone.</p></div>
      <div class="k-card" data-k-reveal><h3>The safety check</h3><p>It steps in about once every ${Math.round(1 / r.seeds.find((s) => s.seed === r.published_seed)!.stepped_in)} days. It helped ${r.seeds.filter((s) => s.checked.bill < s.agent.bill).length} of the ${r.seeds.length} agents on average${r.methods.checked.bill > r.methods.agent.bill ? ", but not the public one" : ""}: looking half an hour ahead is too short to stop a collapse.</p></div>
    </div>`;
  box.querySelectorAll<HTMLButtonElement>("[data-day]").forEach((b) => (b.onclick = () => play(b.dataset.day!)));
}

const HOW: [string, string][] = [
  ["Real days", "Demand and production for 12 regions come from RTE's open data, every half hour. The game uses only hard days, when a lot of power must come from controllable sources."],
  ["Invented trouble", "Cold snaps, wind drops, failed links and heatwaves are added on top. Failures and wind drops come without warning, for you and for the AI."],
  ["A small grid", "12 regions, 23 links, and a standard approximation of power flow. It is not RTE's network: each link stands for all lines between two regions, sized from past flows."],
  ["Cascades", "An overloaded link trips after an hour, or at once above 140%. Its power moves to the others, which may trip in turn. Nothing is scripted."],
  ["The AI", "A small neural network trained with PPO on days from 2013 to 2020. It sees what you see and has the same levers. It maximises a score; it does not understand electricity."],
  ["The safety check", "Before each move, the simulator imagines the next half hour. If a link would trip, a safer move is used. The results show the AI with and without it."],
];
const CONTEXT = `
  <div class="prose">
    <p>Supply and demand on a power grid must match every second. As wind and sun grow, operators have more to juggle, and one lost line can push others over their limit. That is why RTE, which runs France's transmission grid, has asked researchers for help since 2019 with <a href="https://arxiv.org/abs/2103.03104">Learning to Run a Power Network</a>, a series of competitions that now run on its open simulator, <a href="https://github.com/Grid2op/grid2op">Grid2Op</a>. There, agents mostly re-route power inside substations. <a href="https://grid2game.readthedocs.io/en/latest/play_the_game.html">Grid2Game</a> already lets people operate those test grids by hand.</p>
    <p><b>What is different here.</b> Blackout is far simpler and made to be played: real French days, a few levers, a day in 90 seconds, and the AI on the same day beside you. The learning method is standard and the idea of an AI running a grid is not new. The parts put together for this project are the small grid built from open data, the like-for-like test against a rule and an optimiser, and the replay that explains each difference by running the day again.</p>
    <p><b>What it cannot tell you.</b> How the real grid would behave, or whether such an agent should go near one. There is no voltage, no frequency, no market, and Corsica is left out.</p>
    <p class="fine">Data: RTE, éCO2mix, through <a href="https://odre.opendatasoft.com/explore/dataset/eco2mix-regional-cons-def/">ODRÉ</a>, Licence Ouverte 2.0. Outlines: IGN Admin Express, through <a href="https://github.com/gregoiredavid/france-geojson">france-geojson</a>. This is an independent project. RTE has not reviewed or endorsed it.</p>
  </div>`;

export function renderPage(play: (id: string) => void) {
  document.querySelector("#how-cards")!.innerHTML = HOW.map(([a, b]) => `<div class="k-card" data-k-reveal><h3>${a}</h3><p>${b}</p></div>`).join("");
  document.querySelector("#context")!.innerHTML = CONTEXT;
  fetch("results.json").then((r) => { if (!r.ok) throw new Error(); return r.json(); }).then((r) => numbers(r, play))
    .catch(() => { document.querySelector("#numbers")!.innerHTML = '<p class="headline">The results could not be loaded.</p>'; });
}
