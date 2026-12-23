// Who can run the grid: nobody, the hand-written rule, the trained agent, and the agent with its safety check.
// Ports of blackout/baselines.py and blackout/agent.py, held to them by web/test/parity.test.ts.
import { AHEAD, G, HYDRO_CAP, K, L, N, STEPS, STORE_CAP, failedAt, step, type Action, type Day, type State } from "./sim";

export type Policy = (state: State, day: Day) => Action;
export interface Weights { layers: [number[][], number[]][] }
const clamp = (x: number, a: number, b: number) => Math.min(Math.max(x, a), b);
const total = (k: number) => G.leverCap[k].reduce((a, b) => a + b, 0);
const [GAS_N, GAS_S, IMP_N, IMP_S] = [0, 1, 2, 3].map(total);

export const doNothing: Policy = (_, day) => ({ target: day.start, toggle: -1, cut: -1 });

export const rule: Policy = (state, day) => {
  const t = state.t, at = (h: number, z: number) => day.ahead[(t * AHEAD + h) * 2 + z];
  let soon = -Infinity, high = -Infinity, low = Infinity, n3 = 0, s3 = 0;
  for (let h = 0; h < AHEAD; h++) {
    const x = at(h, 0) + at(h, 1);
    if (h < 3) { soon = Math.max(soon, x); n3 += at(h, 0) / 3; s3 += at(h, 1) / 3; }
    high = Math.max(high, x); low = Math.min(low, x);
  }
  soon += 1;
  const level = (at(0, 0) + at(0, 1) - low) / Math.max(high - low, 1);
  const left = Math.max(STEPS - t, 1);
  const even = state.water / (HYDRO_CAP * G.stepH * left);
  const hydro = clamp(even * (0.3 + 1.6 * level), 0, 1);
  let storage = level > 0.75 ? 0.8 : level < 0.25 && state.stored < 0.95 * G.storeGwh ? -0.5 : 0;
  if (left <= 8 && state.stored < G.storeGwh * G.storeStart) storage = Math.min(storage, 0);
  const rest = Math.max(soon - hydro * HYDRO_CAP - storage * STORE_CAP, 0);
  const north = clamp(n3 / Math.max(n3 + s3, 1), 0.3, 0.8);
  let ln = (rest * north) / (GAS_N + IMP_N), ls = (rest * (1 - north)) / (GAS_S + IMP_S);
  const sn = Math.max(ln - 1, 0) * (GAS_N + IMP_N), ss = Math.max(ls - 1, 0) * (GAS_S + IMP_S);
  ln += ss / (GAS_N + IMP_N); ls += sn / (GAS_S + IMP_S);
  return { target: [ln, ls, ln, ls, hydro, storage].map((x, k) => clamp(x, G.leverLow[k], 1)), toggle: -1, cut: -1 };
};

const KINDS = ["cold", "wind", "link", "heat"];

/** What the agent sees. Same order as blackout/agent.py. */
export function observe(state: State, day: Day): Float32Array {
  const t = state.t, p = Math.max(t - 1, 0) * N, left = STEPS - t, a = (2 * Math.PI * t) / STEPS;
  const o = [Math.sin(a), Math.cos(a), t / STEPS, ...state.lever];
  o.push(state.water / 50, Math.min(state.water / (HYDRO_CAP * G.stepH * left), 2), state.stored / G.storeGwh);
  for (const h of G.look) o.push(day.ahead[(t * AHEAD + h) * 2] / 10, day.ahead[(t * AHEAD + h) * 2 + 1] / 10);
  o.push(day.aheadDerate[t]);
  for (let i = p; i < p + N; i++) o.push((day.nuclear[i] + day.wind[i] + day.solar[i] + day.river[i] + day.bio[i] - day.demand[i]) / 5);
  o.push(...state.load);
  for (let l = 0; l < L; l++) o.push(+(state.lock[l] > 1 || failedAt(day, t, l)));
  o.push(...state.open);
  for (let l = 0; l < L; l++) o.push(clamp(state.hot[l], 0, 3) / 2);
  o.push(...state.cut);
  for (const k of KINDS) o.push(+day.events.some((e) => e.kind === k && e.known <= t && e.end > t));
  return Float32Array.from(o);
}

export function forward(w: Weights, obs: ArrayLike<number>): number[] {
  let x = Array.from(obs);
  w.layers.forEach(([m, b], i) => {
    const y = b.slice();
    for (let r = 0; r < x.length; r++) if (x[r]) { const v = x[r], mr = m[r]; for (let c = 0; c < y.length; c++) y[c] += v * mr[c]; }
    x = i < w.layers.length - 1 ? y.map(Math.tanh) : y;
  });
  return x;
}

export const agent = (w: Weights): Policy => (state, day) => {
  const out = forward(w, observe(state, day));
  const target = Array.from(state.lever, (x, k) => x + G.ramp[k] * clamp(out[k], -1, 1));
  let toggle = L, cut = 0;
  for (let l = L - 1; l >= 0; l--) if (state.lock[l] <= 1 && !failedAt(day, state.t, l) && out[K + l] >= out[K + toggle]) toggle = l;
  const c = K + L + 1;
  for (let i = 1; i <= N; i++) if (out[c + i] > out[c + cut]) cut = i;
  return { target, toggle: toggle === L ? -1 : toggle, cut: cut === N ? -1 : cut };
};

/** The day as someone at half hour t can know it: the latest measurements, held for one more half hour. */
export function believed(day: Day, t: number): Day {
  const p = Math.max(t - 1, 0), now = { ...day };
  for (const k of ["demand", "nuclear", "wind", "solar", "river", "bio"] as const) {
    now[k] = day[k].slice();
    now[k].copyWithin(t * N, p * N, p * N + N);
  }
  now.derate = day.derate.slice();
  now.derate[t] = day.derate[p];
  return now;
}

/** Links that would trip in the imagined half hour. */
export function danger(state: State, view: Day, action: Action): number {
  let x = 0;
  for (const wave of step(state, view, action).info.waves) x += wave.length;
  return x;
}

/** Safety check: imagine the action for one half hour; if a link would trip, compare it with leaving the switches alone and with the rule. */
export const guarded = (inner: Policy, stepped?: (t: number) => void): Policy => (state, day) => {
  const first = inner(state, day), view = believed(day, state.t);
  const risk = danger(state, view, first);
  if (risk === 0) return first;
  const options = [first, { target: first.target, toggle: -1, cut: -1 }, { target: rule(state, day).target, toggle: -1, cut: -1 }];
  const risks = [risk, danger(state, view, options[1]), danger(state, view, options[2])];
  const best = risks.indexOf(Math.min(...risks));
  if (best > 0) stepped?.(state.t);
  return options[best];
};
