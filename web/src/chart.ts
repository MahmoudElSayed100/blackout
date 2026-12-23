// The one curve that matters: power needed against power you can give.
import { AHEAD, G, STEPS, type Day, type Info, type State } from "./sim";
import { clock } from "./words";

const CAP = G.leverCap.map((r) => r.reduce((a, b) => a + b, 0));
export const supplyOf = (lever: ArrayLike<number>) => CAP.reduce((s, c, k) => s + c * lever[k], 0);
/** What must come from levers: demand after planned cuts, less nuclear, wind, sun, river and bio. */
export const needOf = (i: Info) => { let s = 0; for (let r = 0; r < i.demand.length; r++) s += i.demand[r] - i.planned[r] - i.fixed[r]; return s; };

/** Where the levers will be if nobody touches them again. */
export function project(state: State, target: ArrayLike<number>, steps: number): number[] {
  const lever = Array.from(state.lever), out: number[] = [];
  let water = state.water, stored = state.stored;
  for (let h = 0; h < steps; h++) {
    for (let k = 0; k < lever.length; k++) lever[k] += Math.min(Math.max(target[k] - lever[k], -G.ramp[k]), G.ramp[k]);
    const hydro = CAP[4] * G.stepH, store = CAP[5] * G.stepH;
    lever[4] = Math.min(lever[4], water / hydro); water -= lever[4] * hydro;
    lever[5] = Math.min(Math.max(lever[5], -(G.storeGwh - stored) / (store * G.storeEff)), stored / store);
    stored -= lever[5] * store * (lever[5] < 0 ? G.storeEff : 1);
    out.push(supplyOf(lever));
  }
  return out;
}

/** The forecast made at half hour t. It starts at t + 1: an order given now acts on t, which nobody has measured yet. */
export function forecast(day: Day, t: number): { at: number; need: number }[] {
  const n = Math.max(Math.min(AHEAD, STEPS - 1 - t), 0);
  return Array.from({ length: n }, (_, h) => ({ at: t + 1 + h, need: day.ahead[(t * AHEAD + h) * 2] + day.ahead[(t * AHEAD + h) * 2 + 1] }));
}
/** The first half hour in which the forecast need passes the supply the levers are heading for, or -1. */
export function shortAt(day: Day, state: State, target: ArrayLike<number>, t: number): number {
  const plan = project(state, target, Math.min(AHEAD + 1, STEPS - t)); // plan[0] is half hour t
  return forecast(day, t).find(({ at, need }) => need > plan[at - t] + 1.5)?.at ?? -1;
}

export interface Line { values: number[]; label: string; style: "need" | "mine" | "ai" }

export class Chart {
  private g: CanvasRenderingContext2D;
  private again = () => {};
  constructor(private canvas: HTMLCanvasElement) {
    this.g = canvas.getContext("2d")!;
    addEventListener("k-theme", () => this.again());
    new ResizeObserver(() => this.again()).observe(canvas);
  }

  private frame(top: number, low: number) {
    const { canvas: c, g } = this, r = c.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
    c.width = Math.round(r.width * d); c.height = Math.round(r.height * d);
    g.setTransform(d, 0, 0, d, 0, 0);
    const s = getComputedStyle(document.documentElement), v = (n: string) => s.getPropertyValue(n).trim();
    const L = 26, R = 8, T = 8, B = 17, w = r.width - L - R, h = r.height - T - B;
    const x = (t: number) => L + (t / STEPS) * w, y = (q: number) => T + h - ((q - low) / (top - low)) * h;
    g.font = '10.5px "JetBrains Mono", monospace'; g.fillStyle = v("--muted"); g.strokeStyle = v("--line"); g.lineWidth = 1;
    g.textAlign = "center"; g.textBaseline = "alphabetic";
    for (let t = 0; t <= STEPS; t += 12) g.fillText(clock(t).slice(0, 2) + "h", Math.min(Math.max(x(t), L + 4), r.width - 12), r.height - 3);
    g.textAlign = "right"; g.textBaseline = "middle";
    for (let q = Math.ceil(low / 10) * 10; q <= top; q += 10) { g.beginPath(); g.moveTo(L, y(q)); g.lineTo(r.width - R, y(q)); g.stroke(); g.fillText(String(q), L - 5, y(q)); }
    return { x, y, v, T, h };
  }

  private path(points: [number, number][]) { const g = this.g; g.beginPath(); points.forEach(([a, b], i) => (i ? g.lineTo(a, b) : g.moveTo(a, b))); }

  /** While playing: past need and supply, forecast, and where the levers are heading. */
  live(day: Day, infos: Info[], states: State[], target: ArrayLike<number>) {
    this.again = () => this.live(day, infos, states, target);
    const t = infos.length, need = infos.map(needOf), have = infos.map((_, i) => supplyOf(states[i + 1].lever));
    const n = Math.min(AHEAD + 1, STEPS - t), next = forecast(day, t);
    const plan = n ? project(states[t], target, n) : [];
    const all = [...need, ...have, ...next.map((q) => q.need), ...plan, 24], f = this.frame(Math.max(...all) * 1.08, Math.min(0, ...all)), { g } = this, { x, y, v } = f;
    const mid = (i: number) => x(i + 0.5);
    for (let i = 0; i < t; i++) if (need[i] > have[i] + 0.05) { g.fillStyle = v("--bad"); g.globalAlpha = 0.45; g.fillRect(x(i), y(need[i]), x(1) - x(0), y(have[i]) - y(need[i])); g.globalAlpha = 1; }
    if (t) {
      this.path([[mid(0), y(Math.min(0, 0))], ...have.map((q, i) => [mid(i), y(q)] as [number, number]), [mid(t - 1), y(0)]]); g.fillStyle = v("--tint"); g.fill();
      g.strokeStyle = v("--violet"); g.lineWidth = 2.5; this.path(have.map((q, i) => [mid(i), y(q)])); g.stroke();
      g.strokeStyle = v("--text"); g.lineWidth = 1.8; this.path(need.map((q, i) => [mid(i), y(q)])); g.stroke();
    }
    if (n) {
      const a = t ? [[mid(t - 1), y(have[t - 1])] as [number, number]] : [], b = t ? [[mid(t - 1), y(need[t - 1])] as [number, number]] : [];
      g.setLineDash([5, 4]); g.strokeStyle = v("--violet"); g.lineWidth = 1.6; this.path([...a, ...plan.map((q, h) => [mid(t + h), y(q)] as [number, number])]); g.stroke();
      g.setLineDash([1.5, 3.5]); g.strokeStyle = v("--text"); g.lineWidth = 2; this.path([...b, ...next.map((q) => [mid(q.at), y(q.need)] as [number, number])]); g.stroke(); g.setLineDash([]);
    }
    this.now(f, t);
  }

  /** Replay: homes dark over the day, both runs, with the moments marked. */
  compare(mine: number[], theirs: number[], t: number, marks: number[]) {
    this.again = () => this.compare(mine, theirs, t, marks);
    const f = this.frame(Math.max(1, ...mine, ...theirs) * 1.1, 0), { g } = this, { x, y, v } = f;
    const bars = (values: number[], colour: string, shift: number, hatch: boolean) => values.forEach((q, i) => {
      if (q < 0.01) return;
      const w = (x(1) - x(0)) * 0.42, a = x(i) + shift * w + 1;
      g.fillStyle = g.strokeStyle = v(colour); g.lineWidth = 1.2;
      if (hatch) g.strokeRect(a, y(q), w - 1, y(0) - y(q)); else g.fillRect(a, y(q), w - 1, y(0) - y(q));
    });
    bars(mine, "--violet", 0, false); bars(theirs, "--neon", 1, true);
    g.fillStyle = v("--text");
    for (const m of marks) { const a = x(m + 0.5); g.beginPath(); g.moveTo(a - 4, f.T); g.lineTo(a + 4, f.T); g.lineTo(a, f.T + 6); g.fill(); }
    this.now(f, t);
  }

  private now({ x, v, T, h }: { x: (t: number) => number; v: (n: string) => string; T: number; h: number }, t: number) {
    const { g } = this;
    g.strokeStyle = v("--neon"); g.lineWidth = 1.2; g.beginPath(); g.moveTo(x(t), T); g.lineTo(x(t), T + h); g.stroke();
  }
  /** Pointer position -> half hour. */
  at(clientX: number) { const r = this.canvas.getBoundingClientRect(); return Math.min(Math.max(Math.floor(((clientX - r.left - 26) / (r.width - 34)) * STEPS), 0), STEPS - 1); }
}
