// The second half: the AI faces the same day, side by side, and the moments that made the difference.
import { Chart } from "./chart";
import { say } from "./game";
import { still } from "./kit/kit.js";
import type { Entry } from "./library";
import { MapView } from "./map";
import type { Moment } from "./review";
import { darkNow, supplied, totals, type Run, type Totals } from "./run";
import { STEPS, type Day } from "./sim";
import { clock, date, euros, homes, percent } from "./words";

const cell = (x: string, best: boolean) => `<td${best ? ' class="best"' : ""}>${x}</td>`;

export function verdict(me: Totals, ai: Totals): string {
  const close = Math.abs(me.bill - ai.bill) < 0.03 * ai.bill;
  if (close) return "A draw, near enough.";
  if (me.bill < ai.bill) return me.dark <= ai.dark + 0.005 ? "You beat the AI." : "You beat the AI on the total bill.";
  if (me.dark < 0.005 && ai.dark < 0.005) return "Nobody lost power. The AI did it for less.";
  if (ai.dark < 0.005) return "The AI kept every light on.";
  return ai.dark < me.dark ? "The AI kept more lights on." : "The AI had the lower total bill.";
}

export class After {
  private left?: MapView; private right?: MapView; private chart?: Chart;
  private t = 0; private timer = 0; private mine!: Run; private theirs!: Run; private moments: Moment[] = []; private day!: Day;
  constructor(private host: HTMLElement, private actions: { again(): void; other(): void; share(): string; glide(el: Element): void }) {}

  waiting() { this.stop(); this.host.hidden = false; this.host.innerHTML = `<p class="wait" role="status">The AI is running your day…</p>`; }
  failed(retry: () => void) {
    this.host.hidden = false;
    this.host.innerHTML = `<p class="wait" role="alert">The AI could not be loaded. Your result still counts. <button class="k-btn ghost">Try again</button></p>`;
    this.host.querySelector("button")!.onclick = retry;
  }
  hide() { this.stop(); this.host.hidden = true; this.host.innerHTML = ""; }
  private stop() { clearInterval(this.timer); this.timer = 0; }

  show(entry: Entry, day: Day, mine: Run, theirs: Run, moments: Moment[], checks: number[]) {
    this.stop();
    Object.assign(this, { mine, theirs, moments, day, t: 0 });
    const a = totals(mine.infos), b = totals(theirs.infos), p = entry.results?.optimiser;
    const low = (x: number, ...all: number[]) => x <= Math.min(...all) + 1e-6;
    const rows: [string, (x: { dark: number; worst: number; cost: number; co2: number; bill: number }) => string, "dark" | "worst" | "cost" | "co2" | "bill"][] = [
      ["Electricity delivered", (x) => percent(1 - x.dark / a.demand), "dark"], ["Homes dark at the worst moment", (x) => homes(x.worst), "worst"],
      ["Running cost", (x) => euros(x.cost), "cost"], ["CO₂", (x) => `${Math.round(x.co2 / 1000)} kt`, "co2"], ["Total bill", (x) => euros(x.bill), "bill"],
    ];
    this.host.hidden = false;
    this.host.innerHTML = `
      <div class="score k-card"><p class="k-pre">${date(entry.id)}</p><h3 class="verdict" tabindex="-1">${verdict(a, b)}</h3>
        <div class="scroll"><table><thead><tr><th scope="col"><span class="k-sr">Measure</span></th><th scope="col">You</th><th scope="col">AI</th>${p ? '<th scope="col">Planner</th>' : ""}</tr></thead>
        <tbody>${rows.map(([name, f, k]) => { const v = [a[k], b[k], ...(p ? [p[k]] : [])]; return `<tr><th scope="row">${name}</th>${[a, b, ...(p ? [p] : [])].map((x, i) => cell(f(x), low(v[i], ...v))).join("")}</tr>`; }).join("")}</tbody></table></div>
        <p class="fine">Total bill: running cost, plus €80 per tonne of CO₂, plus €10,000 for every megawatt-hour not delivered.${p ? " The planner is a classic optimiser that solves equations every half hour. It knows the grid's formulas; the AI had to learn them by trial." : ""}</p>
        <div class="k-cta"><button class="k-btn primary share">Challenge a friend</button><button class="k-btn ghost again">Same day again</button><button class="k-btn ghost other">Another day</button></div>
        <p class="copied" role="status"></p></div>
      <h3 class="sub">The same day, side by side</h3>
      <div class="twins"><figure><canvas role="img" aria-label="Your run"></canvas><figcaption><b>You</b> <span></span></figcaption></figure><figure><canvas role="img" aria-label="The AI's run"></canvas><figcaption><b>AI</b> <span></span></figcaption></figure></div>
      <div class="scrub"><button class="r-icon play" aria-label="Play the replay"></button><input type="range" min="0" max="${STEPS - 1}" value="0" aria-label="Time of day"><b class="when">00:00</b></div>
      <div class="plot tall"><canvas role="img" aria-label="Million homes dark through the day, your run and the AI's"></canvas><p class="legend"><span class="supply solid">you</span><span class="ai">AI</span><span>million homes dark, by hour</span></p></div>
      <p class="note" role="status"></p>
      <ol class="moments">${moments.map((m) => `<li><button class="k-card${m.good ? " good" : ""}" data-t="${m.t}"><time>${clock(m.t)}</time><b>${m.title}</b><span>${m.text}</span></button></li>`).join("")}</ol>
      <p class="fine">Every sentence above comes from running this day again with one thing changed.${checks.length ? ` The safety check overruled the AI ${checks.length === 1 ? "once" : `${checks.length} times`} on this day.` : ""}</p>`;
    const q = <T extends Element>(s: string) => this.host.querySelector<T>(s)!;
    const [c1, c2] = this.host.querySelectorAll<HTMLCanvasElement>(".twins canvas");
    this.left = new MapView(c1); this.right = new MapView(c2); this.left.labels = this.right.labels = false;
    this.chart = new Chart(q<HTMLCanvasElement>(".plot canvas"));
    const slider = q<HTMLInputElement>(".scrub input");
    slider.oninput = () => { this.stop(); this.seek(+slider.value, true); };
    q<HTMLCanvasElement>(".plot canvas").addEventListener("click", (e) => { this.stop(); this.seek(this.chart!.at((e as MouseEvent).clientX), true); });
    q<HTMLButtonElement>(".play").onclick = () => (this.timer ? (this.stop(), this.seek(this.t, true)) : this.start());
    this.host.querySelectorAll<HTMLButtonElement>(".moments button").forEach((x) => (x.onclick = () => { this.stop(); this.seek(+x.dataset.t!, true); this.actions.glide(q(".twins")); }));
    q<HTMLButtonElement>(".again").onclick = this.actions.again; q<HTMLButtonElement>(".other").onclick = this.actions.other;
    q<HTMLButtonElement>(".share").onclick = async () => {
      const text = `Blackout, ${date(entry.id)}: I kept ${percent(supplied(a))} of France supplied for ${euros(a.cost)}. The AI: ${percent(supplied(b))} for ${euros(b.cost)}. Your turn:`, url = this.actions.share(), done = q(".copied");
      try { if (navigator.share && matchMedia("(pointer: coarse)").matches) await navigator.share({ text, url }); else { await navigator.clipboard.writeText(`${text} ${url}`); done.textContent = "Copied: your result and a link to this day."; } }
      catch (e) { if ((e as Error).name !== "AbortError") done.textContent = `${text} ${url}`; }
    };
    this.seek(moments[0]?.t ?? 36, true);
    q<HTMLElement>(".verdict").focus({ preventScroll: true });
    this.actions.glide(q(".score"));
  }

  private start() {
    if (this.t >= STEPS - 1) this.t = -1;
    this.stop(); this.timer = window.setInterval(() => { this.seek(this.t + 1); if (this.t >= STEPS - 1) { this.stop(); this.icon(); } }, still() ? 900 : 420); this.icon();
  }
  private icon() { const b = this.host.querySelector(".play"); if (b) { b.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${this.timer ? "M8 5v14M16 5v14" : "M7 4l13 8-13 8z"}"/></svg>`; b.setAttribute("aria-label", this.timer ? "Pause the replay" : "Play the replay"); } }

  private seek(t: number, jump = false) {
    this.t = t;
    const captions = this.host.querySelectorAll("figcaption span");
    [[this.left!, this.mine], [this.right!, this.theirs]].forEach(([view, run], i) => {
      const m = view as MapView, r = run as Run, d = darkNow(r.infos[t]);
      m.show(r.infos[t], r.states[t + 1], jump);
      captions[i].textContent = d > 0.001 ? `${homes(d)} homes dark` : "all lights on";
    });
    this.host.querySelector<HTMLInputElement>(".scrub input")!.value = String(t);
    this.host.querySelector<HTMLInputElement>(".scrub input")!.setAttribute("aria-valuetext", clock(t));
    this.host.querySelector(".when")!.textContent = clock(t);
    this.host.querySelector(".note")!.textContent = this.day.events.filter((e) => t >= e.begin && t < e.end).map((e) => say[e.kind](e)).join(" ") || " ";
    this.host.querySelectorAll<HTMLElement>(".moments button").forEach((x) => x.setAttribute("aria-current", String(+x.dataset.t! === t)));
    this.chart!.compare(this.mine.infos.map(darkNow), this.theirs.infos.map(darkNow), t, this.moments.map((m) => m.t));
    this.icon();
  }
}
