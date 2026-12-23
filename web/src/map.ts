// France at night on a canvas. One light stands for a fixed share of its region, so the share of lights off is the share of homes dark.
import shape from "./map.json";
import { still } from "./kit/kit.js";
import { G, L, N, type Info, type State } from "./sim";
import { homes, linkName, shortName } from "./words";

const WEST = -5.35, EAST = 8.45, SOUTH = 42.15, NORTH = 51.25, SQUEEZE = Math.cos((46.7 * Math.PI) / 180);
export const RATIO = ((EAST - WEST) * SQUEEZE) / (NORTH - SOUTH);
// Lights go off in a fixed random order inside each region.
const ORDER = (() => {
  const seen = new Array(N).fill(0), count = new Array(N).fill(0);
  shape.lights.forEach((p) => count[p[2]]++);
  let s = 7;
  const rank = shape.lights.map((p) => ({ r: p[2], k: (s = (s * 16807) % 2147483647) }));
  const by = rank.map((_, i) => i).sort((a, b) => rank[a].k - rank[b].k), out = new Float32Array(rank.length);
  for (const i of by) out[i] = (seen[rank[i].r]++ + 0.5) / count[rank[i].r];
  return out;
})();

export type Pick = { type: "link" | "region"; id: number } | null;
interface Colours { land: string; line: string; edge: string; light: string; off: string; flow: string; warn: string; bad: string; text: string; muted: string; bg: string; card: string; night: boolean }

export class MapView {
  private g: CanvasRenderingContext2D;
  private w = 0; private h = 0; private dpr = 1;
  private c!: Colours;
  private info: Info | null = null; private state: State | null = null;
  private dark = new Float64Array(N); private aim = new Float64Array(N);
  private flashes: { l: number; at: number }[] = [];
  private phase = new Float64Array(L);
  private last = 0; private frame = 0; private seen = true;
  private land: HTMLCanvasElement = document.createElement("canvas");
  picked: Pick = null;
  labels = true;
  onDraw?: () => void;

  constructor(private canvas: HTMLCanvasElement) {
    this.g = canvas.getContext("2d")!;
    this.colours();
    addEventListener("k-theme", () => { this.colours(); this.paintLand(); this.poke(); });
    new ResizeObserver(() => this.resize()).observe(canvas);
    new IntersectionObserver(([e]) => { this.seen = e.isIntersecting; if (this.seen) this.poke(); }).observe(canvas);
    this.resize();
  }

  private colours() {
    const s = getComputedStyle(document.documentElement), v = (n: string) => s.getPropertyValue(n).trim();
    const night = document.documentElement.dataset.theme !== "light";
    this.c = { land: v("--bg2"), line: v("--line"), edge: v("--edge"), light: v("--warn"), off: v("--edge"), flow: v("--neon"), warn: v("--warn"), bad: v("--bad"), text: v("--text"), muted: v("--muted"), bg: v("--bg"), card: v("--card"), night };
  }

  private resize() {
    if (!this.c.bg) this.colours(); // the stylesheet can arrive after the script
    const r = this.canvas.getBoundingClientRect();
    if (!r.width) return;
    this.dpr = Math.min(devicePixelRatio || 1, 2);
    this.w = r.width; this.h = r.height;
    this.canvas.width = Math.round(r.width * this.dpr); this.canvas.height = Math.round(r.height * this.dpr);
    this.paintLand(); this.poke();
  }

  xy(lon: number, lat: number): [number, number] {
    const pad = 8, k = Math.min((this.w - 2 * pad) / RATIO, this.h - 2 * pad), w = k * RATIO;
    return [(this.w - w) / 2 + ((lon - WEST) / (EAST - WEST)) * w, (this.h - k) / 2 + ((NORTH - lat) / (NORTH - SOUTH)) * k];
  }
  hub = (i: number) => this.xy(G.regions[i].lon, G.regions[i].lat);
  middle(l: number): [number, number] {
    const [a, b] = G.links[l], [x1, y1] = this.hub(a), [x2, y2] = this.hub(b);
    return [(x1 + x2) / 2, (y1 + y2) / 2];
  }
  /** What is under a finger: hubs win over links. */
  at(x: number, y: number): Pick {
    let best: Pick = null, d = 24;
    for (let i = 0; i < N; i++) { const [a, b] = this.hub(i), e = Math.hypot(a - x, b - y); if (e < d) { d = e; best = { type: "region", id: i }; } }
    if (best && d < 13) return best;
    for (let l = 0; l < L; l++) {
      const [i, j] = G.links[l], [x1, y1] = this.hub(i), [x2, y2] = this.hub(j), dx = x2 - x1, dy = y2 - y1;
      const u = Math.min(Math.max(((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy), 0.15), 0.85), e = Math.hypot(x1 + u * dx - x, y1 + u * dy - y);
      if (e < d) { d = e; best = { type: "link", id: l }; }
    }
    return best;
  }

  /** Show the outcome of a half hour. `jump` skips the transition, for scrubbing. */
  show(info: Info | null, state: State | null, jump = false) {
    this.info = info; this.state = state;
    for (let i = 0; i < N; i++) this.aim[i] = info ? info.dark[i] / info.demand[i] : 0;
    if (jump || still()) this.dark.set(this.aim);
    if (info && !jump && !still()) info.waves.forEach((wave, k) => wave.forEach((l) => this.flashes.push({ l, at: performance.now() + k * 170 })));
    this.poke();
  }
  poke() { if (!this.frame) { this.last = performance.now(); this.frame = requestAnimationFrame(this.tick); } }

  private tick = (now: number) => {
    this.frame = 0;
    if (!this.w) return;
    if (!this.c.bg) { this.colours(); this.paintLand(); }
    const dt = Math.min((now - this.last) / 1000, 0.1);
    this.last = now;
    for (let i = 0; i < N; i++) this.dark[i] += (this.aim[i] - this.dark[i]) * Math.min(1, dt * 6);
    if (this.info) for (let l = 0; l < L; l++) this.phase[l] -= dt * Math.sign(this.info.flow[l]) * (6 + 34 * Math.min(Math.abs(this.info.load[l]), 1.5));
    this.flashes = this.flashes.filter((f) => now - f.at < 900);
    this.draw(now);
    if (this.seen && !still() && !document.hidden) this.frame = requestAnimationFrame(this.tick);
    else if (this.seen && !still()) setTimeout(() => this.poke(), 400);
  };

  private paintLand() {
    const c = this.land;
    c.width = this.canvas.width; c.height = this.canvas.height;
    const g = c.getContext("2d")!;
    g.scale(this.dpr, this.dpr);
    g.fillStyle = this.c.land; g.strokeStyle = this.c.line; g.lineWidth = 1; g.lineJoin = "round";
    for (const rings of shape.rings) { g.beginPath(); this.trace(g, rings); g.fill(); g.stroke(); }
  }
  private trace(g: CanvasRenderingContext2D, rings: number[][][]) {
    for (const ring of rings) { ring.forEach((p, i) => { const [x, y] = this.xy(p[0], p[1]); if (i) g.lineTo(x, y); else g.moveTo(x, y); }); g.closePath(); }
  }

  private draw(now: number) {
    const { g, c, w, h } = this, small = w < 430;
    g.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    g.drawImage(this.land, 0, 0, w, h);

    // Regions losing power get stripes too, so darkness is not told by colour alone.
    for (let i = 0; i < N; i++) if (this.dark[i] > 0.02) {
      g.save(); g.beginPath(); this.trace(g, shape.rings[i]); g.clip();
      g.fillStyle = c.bad; g.globalAlpha = 0.07 + 0.13 * this.dark[i]; g.fillRect(0, 0, w, h);
      g.globalAlpha = 0.25 + 0.3 * this.dark[i]; g.strokeStyle = c.bad; g.lineWidth = 1; g.beginPath();
      for (let x = -h; x < w; x += 9) { g.moveTo(x, h); g.lineTo(x + h, 0); }
      g.stroke(); g.restore();
    }

    if (c.night) {
      g.globalCompositeOperation = "lighter";
      for (const [, lon, lat, people, r] of shape.cities as [string, number, number, number, number][]) {
        const [x, y] = this.xy(lon, lat), a = 1 - this.dark[r], R = (w / 600) * (7 + 0.75 * Math.sqrt(people));
        if (a < 0.02) continue;
        const f = g.createRadialGradient(x, y, 0, x, y, R);
        f.addColorStop(0, `rgba(255,193,94,${0.3 * a * a})`); f.addColorStop(0.35, `rgba(255,170,80,${0.1 * a * a})`); f.addColorStop(1, "rgba(255,160,70,0)");
        g.fillStyle = f; g.fillRect(x - R, y - R, 2 * R, 2 * R);
      }
      g.globalCompositeOperation = "source-over";
    }
    const s = small ? 1 : 1.35, lights = shape.lights;
    for (const on of [false, true]) {
      g.fillStyle = on ? c.light : c.off; g.globalAlpha = on ? (c.night ? 0.85 : 0.7) : 0.35;
      for (let k = 0; k < lights.length; k++) {
        const p = lights[k];
        if (ORDER[k] >= this.dark[p[2]] !== on) continue;
        if (small && k % 2) continue;
        const [x, y] = this.xy(p[0], p[1]);
        g.fillRect(x - s / 2, y - s / 2, s, s);
      }
    }
    g.globalAlpha = 1;
    this.drawLinks(now, small);
    this.drawHubs(small);
    this.onDraw?.();
  }

  private drawLinks(now: number, small: boolean) {
    const { g, c, info, state } = this;
    g.lineCap = "round";
    for (let l = 0; l < L; l++) {
      const [a, b] = G.links[l], [x1, y1] = this.hub(a), [x2, y2] = this.hub(b);
      const load = info ? Math.abs(info.load[l]) : 0, live = info ? !!info.live[l] && !info.tripped[l] : true, width = (small ? 1.1 : 1.5) + G.limit[l] * (small ? 0.35 : 0.5);
      const colour = load > 1 ? c.bad : load > 0.8 ? c.warn : c.flow;
      if (this.picked?.type === "link" && this.picked.id === l) { g.strokeStyle = c.text; g.globalAlpha = 0.35; g.lineWidth = width + 9; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); g.globalAlpha = 1; }
      if (!live) {
        const byHand = !!state?.open[l] && !state.lock[l];
        g.setLineDash([1, 6]); g.strokeStyle = byHand ? c.muted : c.bad; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); g.setLineDash([]);
        const [mx, my] = this.middle(l), q = small ? 4 : 5;
        g.fillStyle = c.bg; g.beginPath(); g.arc(mx, my, q + 4, 0, 7); g.fill();
        g.lineWidth = 1.8; g.beginPath();
        if (byHand) { g.arc(mx, my, q, 0.6, 5.7); } else { g.moveTo(mx - q, my - q); g.lineTo(mx + q, my + q); g.moveTo(mx + q, my - q); g.lineTo(mx - q, my + q); }
        g.stroke();
        continue;
      }
      g.strokeStyle = c.bg; g.globalAlpha = 0.55; g.lineWidth = width + 2.5; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
      g.strokeStyle = colour; g.globalAlpha = load > 0.8 ? 0.75 : 0.28; g.lineWidth = width; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke();
      if (info && load > 0.03) {
        g.globalAlpha = load > 0.8 ? 1 : 0.85; g.lineWidth = Math.max(width * 0.62, 1.4); g.strokeStyle = load > 0.8 ? c.text : colour;
        g.setLineDash([0.1, small ? 9 : 12]); g.lineDashOffset = this.phase[l]; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); g.setLineDash([]);
      }
      g.globalAlpha = 1;
    }
    if (info && this.w > 250) for (let l = 0; l < L; l++) {
      const load = Math.abs(info.load[l]);
      if (load > 0.9 && info.live[l]) { const [x, y] = this.middle(l); this.pill(x, y, `${Math.round(load * 100)}%${load > 1 ? " !" : ""}`, load > 1 ? c.bad : c.warn, small); }
    }
    for (const f of this.flashes) {
      const u = (now - f.at) / 900;
      if (u < 0) continue;
      const [x, y] = this.middle(f.l);
      g.strokeStyle = c.bad; g.globalAlpha = 1 - u; g.lineWidth = 3 * (1 - u) + 0.5; g.beginPath(); g.arc(x, y, 6 + 38 * u, 0, 7); g.stroke(); g.globalAlpha = 1;
    }
  }

  private pill(x: number, y: number, text: string, colour: string, small: boolean) {
    const { g, c } = this;
    g.font = `600 ${small ? 10 : 11.5}px "JetBrains Mono", monospace`; g.textAlign = "center"; g.textBaseline = "middle";
    const w = g.measureText(text).width + 10, h = small ? 15 : 18;
    x = Math.min(Math.max(x, w / 2 + 2), this.w - w / 2 - 2);
    g.fillStyle = c.card; g.strokeStyle = colour; g.lineWidth = 1.2; g.beginPath(); g.roundRect(x - w / 2, y - h / 2, w, h, h / 2); g.fill(); g.stroke();
    g.fillStyle = colour; g.fillText(text, x, y + 0.5);
  }

  private drawHubs(small: boolean) {
    const { g, c, info, state } = this;
    for (let i = 0; i < N; i++) {
      const [x, y] = this.hub(i), out = this.dark[i], on = this.picked?.type === "region" && this.picked.id === i;
      g.fillStyle = c.card; g.strokeStyle = on ? c.text : out > 0.02 ? c.bad : c.flow; g.lineWidth = on ? 2.5 : 1.6;
      g.beginPath(); g.arc(x, y, small ? 4.5 : 6, 0, 7); g.fill(); g.stroke();
      if (state?.cut[i]) { g.strokeStyle = c.bad; g.beginPath(); g.moveTo(x - 3, y); g.lineTo(x + 3, y); g.stroke(); }
      if (out > 0.02 && this.aim[i] > 0.02 && info && this.w > 250) this.pill(x, y + (small ? 14 : 18), `${homes(info.dark[i]).replace(" million", "M").replace(",000", "k")} dark`, c.bad, small);
      else if (this.labels && !small) {
        g.font = '500 11.5px "Space Grotesk", sans-serif'; g.textAlign = "center"; g.textBaseline = "top"; g.lineWidth = 3; g.strokeStyle = c.bg; g.strokeText(shortName(i), x, y + 10); g.fillStyle = c.text; g.fillText(shortName(i), x, y + 10);
      }
    }
  }

  /** For screen readers. */
  describe(): string {
    const { info } = this;
    if (!info) return "Map of France, all lights on.";
    const out = [...info.dark].map((d, i) => [d, i] as const).filter(([d]) => d > 0.01).map(([d, i]) => `${shortName(i)} ${homes(d)} homes dark`);
    const hot = [...info.load].map((x, l) => [Math.abs(x), l] as const).filter(([x]) => x > 1).map(([x, l]) => `${linkName(l)} at ${Math.round(x * 100)}%`);
    return [out.length ? out.join(", ") : "All homes have power", hot.length ? `Overloaded: ${hot.join(", ")}` : ""].filter(Boolean).join(". ") + ".";
  }
}
