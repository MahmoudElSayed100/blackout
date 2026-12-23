// The control room: you against one day.
import { Chart, needOf, shortAt, supplyOf } from "./chart";
import { still } from "./kit/kit.js";
import { MapView, type Pick } from "./map";
import { darkNow, totals, type Run } from "./run";
import { G, K, L, N, STEPS, failedAt, start, step, type Action, type Day, type DayEvent } from "./sim";
import { neighbour } from "./spots";
import { clock, euros, gw, homes, LEVERS, linkName, percent, regionName } from "./words";

const BEAT = 1900; // ms per half hour: a day takes about 90 seconds
const ICON = ["M6 21V10l6-7 6 7v11M10 21v-6h4v6", "M6 21V10l6-7 6 7v11M10 21v-6h4v6", "M3 12h14M12 6l6 6-6 6M21 4v16", "M3 12h14M12 6l6 6-6 6M21 4v16", "M12 3s7 7.5 7 12a7 7 0 0 1-14 0c0-4.5 7-12 7-12z", "M3 8h16v9H3zM19 11h2v3h-2M8 10l-2 3h4l-2 3"];
const HINT = ["full power takes 4 h", "full power takes 4 h", "full power takes 3½ h", "full power takes 3½ h", "fast, but the water runs out", "left fills it"];

export const say: Record<DayEvent["kind"], (e: DayEvent) => string> = {
  cold: (e) => `Cold from ${clock(e.begin)}: up to ${Math.round(e.size * 100)}% more demand.`,
  heat: (e) => `Heatwave until ${clock(e.end)}: more demand, weaker reactors, links carry 15% less.`,
  wind: (e) => `The wind is dropping: ${Math.round(e.size * 100)}% less until ${clock(e.end)}.`,
  link: (e) => `${linkName(e.link)} has failed. Back at ${clock(e.end)}.`,
};

const small = () => matchMedia("(max-width: 860px), (max-height: 520px)").matches;
const html = (s: string) => { const t = document.createElement("template"); t.innerHTML = s.trim(); return t.content.firstElementChild as HTMLElement; };

export class Game {
  readonly root: HTMLElement;
  map: MapView;
  private chart: Chart;
  private day: Day | null = null;
  private run: Run = { states: [], infos: [], actions: [] };
  private target: number[] = new Array(K).fill(0);
  private queue: Action[] = [];
  private timer = 0; private due = 0; private left = BEAT; private speed = 1;
  private picked: Pick = null; private told = ""; private news: { at: number; text: string } | null = null; private noticeUntil = 0;
  playing = false;
  private $ = <T extends HTMLElement = HTMLElement>(q: string) => this.root.querySelector<T>(q)!;

  constructor(host: HTMLElement, private ended: (run: Run) => void) {
    this.root = html(`<div class="room k-window" tabindex="-1" aria-label="Control room">
      <div class="bar">
        <div><b class="time">00:00</b><small class="what">control room</small></div>
        <div><b class="lit">100%</b><small>homes lit</small></div>
        <div><b class="bill">€0 M</b><small>cost so far</small></div>
        <div class="keys"><button class="r-icon pause" aria-label="Pause" disabled></button><button class="r-icon fast" aria-label="1× speed" disabled>1×</button></div>
      </div>
      <div class="body">
        <div class="board"><canvas role="img" aria-label="Map of France, all lights on."></canvas><div class="spots" role="group" aria-label="Regions and links. Arrow keys move, Enter selects."></div><div class="banner" hidden></div><div class="cover"></div></div>
        <div class="sheet" hidden></div>
        <div class="desk">
          <p class="coach" role="status"></p>
          <div class="plot"><canvas role="img" aria-label="Power needed and your supply over the day, in gigawatts"></canvas>
            <p class="legend"><span class="need">needed</span><span class="supply">your supply</span><span class="dash">dashed: what comes next</span></p></div>
          <div class="levers"></div>
        </div>
      </div></div>`);
    host.append(this.root);
    this.map = new MapView(this.$<HTMLCanvasElement>(".board canvas"));
    this.chart = new Chart(this.$<HTMLCanvasElement>(".plot canvas"));
    this.buildLevers(); this.buildSpots(); this.setPauseIcon();
    this.$(".pause").onclick = () => this.toggle();
    this.$(".fast").onclick = () => { this.speed = this.speed === 1 ? 2 : 1; this.$(".fast").textContent = `${this.speed}×`; this.$(".fast").setAttribute("aria-label", `${this.speed}× speed`); this.$(".fast").classList.toggle("active", this.speed === 2); if (this.playing) this.schedule(BEAT / this.speed); };
    this.$(".board canvas").addEventListener("click", (e) => { const r = (e.target as HTMLElement).getBoundingClientRect(); this.pick(this.map.at((e as MouseEvent).clientX - r.left, (e as MouseEvent).clientY - r.top)); });
    this.root.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && this.picked) { this.pick(null); e.stopPropagation(); }
      if (e.key === " " && !(e.target as HTMLElement).closest("button") && this.day && this.run.infos.length < STEPS) { e.preventDefault(); this.toggle(); }
    });
    document.addEventListener("visibilitychange", () => { if (document.hidden && this.playing) this.toggle(); });
  }

  get cover() { return this.$(".cover"); }

  private buildLevers() {
    const box = this.$(".levers");
    for (let k = 0; k < K; k++) {
      const low = G.leverLow[k] * 100;
      const el = html(`<label class="lever"><span class="name"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${ICON[k]}"/></svg>${LEVERS[k]}<output></output></span>
        <span class="track${low ? " both" : ""}"><i></i><input type="range" min="${low}" max="100" step="1" value="0" disabled></span><small>${HINT[k]}</small></label>`);
      el.querySelector("input")!.oninput = (e) => { this.target[k] = +(e.target as HTMLInputElement).value / 100; this.paint(); };
      box.append(el);
    }
  }
  /** Invisible buttons over the map, so that it also works with a keyboard and a screen reader. */
  private buildSpots() {
    const box = this.$(".spots");
    const add = (type: "region" | "link", id: number, name: string) => {
      const b = html(`<button tabindex="-1" aria-label="${name}"></button>`) as HTMLButtonElement;
      b.onclick = () => this.pick({ type, id });
      b.dataset.at = `${type}-${id}`;
      box.append(b);
    };
    const spots = box.children as HTMLCollectionOf<HTMLButtonElement>;
    box.addEventListener("focusin", (e) => { for (const b of spots) b.tabIndex = b === e.target ? 0 : -1; });
    box.addEventListener("keydown", (e) => {
      const way = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] }[e.key], from = [...spots].indexOf(e.target as HTMLButtonElement);
      if (!way || from < 0) return;
      e.preventDefault();
      const to = neighbour([...spots].map((_, j) => this.spot(j)), from, way);
      if (to >= 0) spots[to].focus({ preventScroll: true });
    });
    for (let i = 0; i < N; i++) add("region", i, `Region ${regionName(i)}`);
    for (let l = 0; l < L; l++) add("link", l, `Link ${linkName(l)}`);
    const place = () => { [...box.children].forEach((b, j) => { const [x, y] = this.spot(j); (b as HTMLElement).style.translate = `${x}px ${y}px`; }); };
    new ResizeObserver(() => requestAnimationFrame(place)).observe(box);
  }

  private spot = (j: number) => (j < N ? this.map.hub(j) : this.map.middle(j - N));

  prepare(title: string) {
    clearTimeout(this.timer);
    this.playing = false; this.day = null; this.queue = []; this.pick(null);
    this.run = { states: [], infos: [], actions: [] };
    this.$(".what").textContent = title;
    this.$(".time").textContent = "00:00"; this.$(".lit").textContent = "100%"; this.$(".bill").textContent = "€0 M";
    this.$(".banner").hidden = true; this.cover.hidden = false;
    this.root.classList.remove("on");
    this.enable(false); this.map.show(null, null, true); this.$(".board canvas").setAttribute("aria-label", this.map.describe());
  }
  private enable(on: boolean) {
    this.root.querySelectorAll<HTMLInputElement | HTMLButtonElement>(".levers input, .keys button").forEach((x) => (x.disabled = !on));
    this.root.querySelectorAll<HTMLButtonElement>(".spots button").forEach((x, j) => (x.tabIndex = on && j === 0 ? 0 : -1));
  }

  begin(day: Day) {
    this.day = day; this.cover.hidden = true; this.root.classList.add("on");
    const first = start(day);
    this.run = { states: [first], infos: [], actions: [] };
    this.target = day.start.slice(); this.queue = []; this.noticeUntil = 0; this.news = null;
    this.root.querySelectorAll<HTMLInputElement>(".levers input").forEach((x, k) => (x.value = String(Math.round(this.target[k] * 100))));
    this.playing = true; this.root.classList.remove("paused"); this.setPauseIcon();
    this.enable(true); this.announce(); this.paint(); this.schedule(BEAT * 1.6);
    this.root.focus({ preventScroll: true });
  }

  toggle() {
    if (!this.day || this.run.infos.length >= STEPS) return;
    this.playing = !this.playing;
    if (this.playing) this.schedule(this.left); else { clearTimeout(this.timer); this.left = Math.max(this.due - performance.now(), 200); }
    this.root.classList.toggle("paused", !this.playing);
    this.setPauseIcon(); this.coach();
  }
  private setPauseIcon() {
    const b = this.$(".pause");
    b.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${this.playing ? "M8 5v14M16 5v14" : "M7 4l13 8-13 8z"}"/></svg>`;
    b.setAttribute("aria-label", this.playing ? "Pause" : "Continue");
  }
  private schedule(ms: number) { clearTimeout(this.timer); this.due = performance.now() + ms; this.timer = window.setTimeout(() => this.tick(), ms); }

  /** One switch order per half hour, the same limit as the agent has. */
  private order(kind: "toggle" | "cut", id: number) {
    const same = this.queue.findIndex((q) => q[kind] === id);
    if (same >= 0) { this.queue[same][kind] = -1; this.queue = this.queue.filter((q) => q.toggle >= 0 || q.cut >= 0); }
    else {
      const free = this.queue.find((q) => q[kind] < 0);
      if (free) free[kind] = id; else this.queue.push({ target: [], toggle: -1, cut: -1, [kind]: id } as Action);
    }
    this.pick(null); this.coach();
  }

  private tick() {
    const day = this.day!, { states, infos, actions } = this.run, q = this.queue.shift();
    const action: Action = { target: this.target.slice(), toggle: q?.toggle ?? -1, cut: q?.cut ?? -1 };
    const next = step(states[states.length - 1], day, action);
    actions.push(action); states.push(next.state); infos.push(next.info);
    this.map.show(next.info, next.state);
    if (infos.length === STEPS) { this.playing = false; this.enable(false); this.setPauseIcon(); this.pick(null); this.paint(); this.root.classList.remove("on"); this.timer = window.setTimeout(() => this.ended(this.run), still() ? 0 : 900); return; }
    this.announce(); this.paint(); if (this.picked) this.pick(this.picked);
    this.schedule(BEAT / this.speed);
  }

  private announce() {
    const t = this.run.infos.length, fresh = this.day!.events.filter((e) => Math.max(e.known, 0) === t);
    const box = this.$(".banner");
    if (fresh.length) { const text = fresh.map((e) => say[e.kind](e)).join(" "); box.textContent = text; this.news = { at: t, text }; box.hidden = false; this.noticeUntil = t + 3; }
    else if (t >= this.noticeUntil) box.hidden = true;
  }

  private paint() {
    if (!this.day) return;
    const { states, infos } = this.run, t = infos.length, s = states[t], sum = totals(infos), last = infos[t - 1];
    this.$(".time").textContent = clock(t);
    const lit = last ? 1 - darkNow(last) / last.demand.reduce((a, b) => a + b, 0) : 1;
    this.$(".lit").textContent = percent(lit); this.$(".lit").classList.toggle("bad", lit < 0.9995);
    this.$(".bill").textContent = euros(sum.cost);
    this.chart.live(this.day, infos, states, this.target);
    this.root.querySelectorAll<HTMLElement>(".lever").forEach((el, k) => {
      const cap = supplyOf(Array.from({ length: K }, (_, j) => +(j === k))), low = G.leverLow[k], span = 1 - low, fill = el.querySelector<HTMLElement>("i")!;
      const a = (Math.min(s.lever[k], 0) - low) / span, b = (Math.max(s.lever[k], 0) - low) / span;
      fill.style.left = `${a * 100}%`; fill.style.width = `${(b - a) * 100}%`;
      el.querySelector("output")!.textContent = gw(s.lever[k] * cap).replace("-", "−");
      const small = el.querySelector("small")!;
      if (k === 4) small.textContent = `${(s.water / cap).toFixed(1)} h left at full power`;
      if (k === 5) small.textContent = `${Math.round((100 * s.stored) / G.storeGwh)}% full, left fills it`;
      el.querySelector("input")!.setAttribute("aria-valuetext", `asked ${gw(this.target[k] * cap)}, now ${gw(s.lever[k] * cap)}`);
    });
    this.$(".board canvas").setAttribute("aria-label", this.map.describe());
    this.coach();
  }

  /** One short line: the most urgent thing on the board. */
  private coach() {
    if (!this.day) return;
    const { states, infos } = this.run, t = infos.length, s = states[t], i = infos[t - 1], box = this.$(".coach");
    let text = "", tone = "";
    const orders = this.queue.flatMap((q) => [q.toggle >= 0 ? linkName(q.toggle) : "", q.cut >= 0 ? regionName(q.cut) : ""]).filter(Boolean);
    const hot = i ? [...i.load].map((x, l) => ({ x: Math.abs(x), l })).filter((q) => q.x > 1 && i.live[q.l]).sort((a, b) => s.hot[b.l] - s.hot[a.l] || b.x - a.x)[0] : undefined;
    const have = supplyOf(s.lever), need = i ? needOf(i) : 0, dark = i ? darkNow(i) : 0, reserve = i ? i.reserve.reduce((a, b) => a + b, 0) : 0;
    const short = shortAt(this.day, s, this.target, t);
    if (!this.playing && t < STEPS) text = "Paused. You can still give orders.";
    else if (i && i.waves.length > 1) { text = `Cascade: ${i.waves.flat().length} links tripped one after another.`; tone = "bad"; }
    else if (i && i.waves.length) { text = `${linkName(i.waves[0][0])} tripped. Its power now takes other roads.`; tone = "bad"; }
    else if (hot) { const wait = G.tripAfter + 1 - s.hot[hot.l]; text = `${linkName(hot.l)} at ${Math.round(hot.x * 100)}%. ${wait <= 1 ? "It trips in the next half hour." : "It trips if this lasts an hour."} Produce on the side the dots flow to, or switch it off.`; tone = "bad"; }
    else if (dark > 0.05) { text = need > have + 0.5 ? `${homes(dark)} homes dark: ${gw(need - have)} short, and the reserve covers ${gw(reserve)} of it. Raise supply.` : `${homes(dark)} homes dark, cut off or switched off.`; tone = "bad"; }
    else if (need > have + 0.3) { text = `The emergency reserve is covering ${gw(need - have)}. It is expensive and nearly all there is.`; tone = "warn"; }
    else if (t < 2) text = "Keep your supply just above the need. The dashed lines show what comes next.";
    else if (short >= 0) { text = `Need passes your supply at ${clock(short)}. Slow levers must start before.`; tone = "warn"; }
    else if (i && have - need > 4) text = `${gw(have - need)} more than needed. The surplus is sold cheaply.`;
    else text = "Balanced.";
    // On a phone the banner would cover the map, so an event takes this line for half an hour, or an hour if nothing is urgent.
    if (this.news && this.playing && small() && t < this.news.at + (tone === "bad" ? 1 : 2)) { text = this.news.text; tone = "warn"; }
    if (orders.length) text += ` Ordered: ${orders.join(", ")}.`;
    box.className = `coach ${tone}`;
    if (text !== this.told) box.textContent = this.told = text;
  }

  private pick(p: Pick) {
    if (p && (!this.day || this.run.infos.length >= STEPS)) return;
    this.picked = this.map.picked = p; this.map.poke();
    const box = this.$(".sheet"), had = box.contains(document.activeElement);
    box.hidden = !p;
    if (!p) { if (had) this.root.focus({ preventScroll: true }); return; }
    const t = this.run.infos.length, s = this.run.states[t], i = this.run.infos[t - 1];
    let title = "", text = "", action = "", dead = false;
    if (p.type === "link") {
      const down = s.lock[p.id] > 1, failed = failedAt(this.day!, t, p.id), load = Math.abs(i?.load[p.id] ?? 0);
      dead = down || failed; title = linkName(p.id);
      text = failed ? "Failed. Crews are on it." : down ? `Tripped. Back in ${((s.lock[p.id] - 1) / 2).toFixed(1)} h.` : s.open[p.id] ? "Switched off by you." : `Carries ${Math.round(load * 100)}% of its limit of ${gw(G.limit[p.id])}.`;
      action = this.queue.some((q) => q.toggle === p.id) ? "Cancel the order" : s.open[p.id] ? "Switch on" : "Switch off";
    } else {
      const d = i ? i.demand[p.id] : this.day!.demand[p.id];
      title = regionName(p.id); text = `Uses ${gw(d)}. A cut darkens ${homes(d * G.cutShare)} homes until you end it.`;
      action = this.queue.some((q) => q.cut === p.id) ? "Cancel the order" : s.cut[p.id] ? "End the cut" : "Cut 15% of homes";
    }
    box.innerHTML = `<div><b>${title}</b><span>${text}</span></div><button class="k-btn ${p.type === "region" && !s.cut[p.id] ? "danger" : "primary"}"${dead ? " disabled" : ""}>${action}</button><button class="r-icon" aria-label="Close">×</button>`;
    const [go, close] = box.querySelectorAll("button");
    go.onclick = () => this.order(p.type === "link" ? "toggle" : "cut", p.id);
    close.onclick = () => this.pick(null);
    if (had || document.activeElement?.closest(".spots")) (dead ? close : go).focus({ preventScroll: true });
  }
}
