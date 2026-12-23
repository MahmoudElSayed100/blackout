import "./kit/kit.css";
import "./style.css";
import Lenis from "./kit/vendor/lenis.mjs";
import { mount, still } from "./kit/kit.js";
import { After } from "./after";
import { Game } from "./game";
import { challenge, entries, hardness, load, today, type Entry } from "./library";
import { MapView } from "./map";
import type { Moment } from "./review";
import { darkNow, repeat, type Run } from "./run";
import { STEPS, type Action, type Day } from "./sim";
import { renderPage } from "./page";
import type { Ask } from "./worker";
import { clock, date, homes } from "./words";

const $ = <T extends HTMLElement = HTMLElement>(q: string) => document.querySelector<T>(q)!;
const WEIGHTS = new URL("agent.json", document.baseURI).href;

// ---- the AI lives in a worker ----
let worker: Worker | null = null, asked = 0;
interface Answer { actions: Action[]; checks: number[]; moments?: Moment[] }
function ask(day: Day, mine?: Action[]): Promise<Answer> {
  worker ??= new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
  const id = ++asked, w = worker;
  return new Promise((ok, no) => {
    const stop = () => { w.removeEventListener("message", hear); w.removeEventListener("error", fail); };
    const hear = ({ data }: MessageEvent) => { if (data.id !== id) return; stop(); if (data.error) no(new Error(data.error)); else ok(data); };
    const fail = () => { stop(); worker = null; no(new Error("worker")); };
    w.addEventListener("message", hear); w.addEventListener("error", fail);
    w.postMessage({ id, day, weights: WEIGHTS, mine } satisfies Ask);
  });
}

// ---- choosing and playing a day ----
let list: Entry[] = [], entry: Entry, day: Day | null = null, token = 0;
const game = new Game($("#game"), finish);
const after = new After($("#after"), { again: () => choose(entry, true), other: () => choose(list[Math.floor(Math.random() * list.length)], true), share: () => link(entry), glide: (el) => kit.glide(el) });
const link = (e: Entry) => { const u = new URL(location.href); u.search = `?day=${e.id}`; u.hash = "play"; return u.href; };

function choose(e: Entry, go = false) {
  const mine = ++token, now = today(), isToday = e === challenge(list, now.number);
  entry = e; day = null; after.hide();
  game.prepare(date(e.id, false));
  const label = isToday ? `Daily challenge ${now.number}` : "Chosen day";
  const known = e.events.filter((x) => x.kind === "cold" || x.kind === "heat").map((x) => (x.kind === "cold" ? "cold snap expected" : "heatwave expected"));
  game.cover.innerHTML = `<div class="card"><p class="k-pre">${label}</p><h3>${date(e.id)}</h3><p class="fine">A real day in France: ${hardness(e)}${known.length ? `, ${known[0]}` : ""}.</p>
    <ul><li><b>Move the levers</b> so your supply stays just above the need.</li><li><b>Watch the links.</b> Red for an hour, and they trip.</li><li><b>Tap the map</b> to switch a link or cut a few homes to save the rest.</li></ul>
    <button class="k-btn primary go">Start the day</button>
    <label class="pick">or pick a day <select class="k-field">${list.map((x) => `<option value="${x.id}"${x === e ? " selected" : ""}>${date(x.id, false)}, ${hardness(x)}</option>`).join("")}</select></label></div>`;
  const button = game.cover.querySelector<HTMLButtonElement>(".go")!;
  button.onclick = async () => {
    button.disabled = true; button.textContent = "Loading…";
    try { const d = await load(e); if (mine !== token) return; day = d; ask(d).catch(() => {}); kit.glide(game.root); game.begin(d); }
    catch { if (mine === token) { button.disabled = false; button.textContent = "Could not load the day. Try again"; } }
  };
  game.cover.querySelector("select")!.onchange = (x) => choose(list.find((y) => y.id === (x.target as HTMLSelectElement).value)!);
  if (go) { kit.glide(game.root); button.focus({ preventScroll: true }); }
}

function finish(run: Run) {
  const mine = token, d = day!, e = entry;
  after.waiting();
  ask(d, run.actions)
    .then((a) => { if (mine === token) after.show(e, d, run, repeat(d, a.actions), a.moments ?? [], a.checks); })
    .catch(() => { if (mine === token) after.failed(() => finish(run)); });
}

// ---- page ----
const kit = mount({
  project: "blackout",
  repo: "https://github.com/MahmoudElSayed100/blackout",
  sections: [{ id: "play", label: "play", layout: "grid" }, { id: "results", layout: "ball" }, { id: "how", label: "how", layout: "clusters" }, { id: "why", label: "context", layout: "scatter" }],
  quips: ["no real grid was harmed", "50 Hz or nothing"],
  commands: {
    play: { help: "take today's shift", run: (_, t) => { t.close(); if (list.length) choose(challenge(list, today().number), true); } },
    day: { help: "day 2022-12-12: play that day", run: (arg, t) => { const e = list.find((x) => x.id === arg.trim()); if (!e) return `no such day. there are ${list.length}, for example ${list.slice(0, 3).map((x) => x.id).join(", ")}`; t.close(); choose(e, true); } },
  },
  Lenis,
});
$("#term").onclick = () => kit.openTerminal();
$("[data-go=play]").onclick = (e) => { e.preventDefault(); kit.glide(game.root); game.cover.querySelector<HTMLElement>(".go")?.focus({ preventScroll: true }); };
renderPage((id) => { const e = list.find((x) => x.id === id); if (e) choose(e, true); });

/** The map in the hero replays the AI's shift on today's challenge. */
async function hero(e: Entry) {
  const canvas = $<HTMLCanvasElement>("#hero-map"), note = $("#hero-note");
  if (!canvas.offsetParent) return;
  const map = new MapView(canvas); map.labels = false;
  if (still()) return;
  const d = await load(e), run = repeat(d, (await ask(d)).actions);
  let t = 0;
  setInterval(() => {
    if (document.hidden || scrollY > innerHeight) return;
    map.show(run.infos[t], run.states[t + 1], t === 0);
    const dark = darkNow(run.infos[t]);
    note.textContent = `${clock(t)} · AI on shift · ${dark > 0.001 ? `${homes(dark)} homes dark` : "all lights on"}`;
    t = (t + 1) % STEPS;
  }, 900);
}

entries().then((all) => {
  list = all;
  const wanted = new URLSearchParams(location.search).get("day"), e = list.find((x) => x.id === wanted) ?? challenge(list, today().number);
  choose(e, !!wanted && location.hash === "#play");
  setTimeout(() => hero(e).catch(() => {}), 1200);
}).catch(() => { game.cover.innerHTML = `<div class="card"><h3>The days could not be loaded.</h3><button class="k-btn primary" onclick="location.reload()">Reload</button></div>`; });
