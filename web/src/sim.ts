// The physics for one day in the browser. A line-by-line port of blackout/sim.py; web/test/parity.test.ts compares the two.
import grid from "./grid.json";

export const G = grid;
export const N = grid.regions.length;
export const L = grid.links.length;
export const K = grid.leverCap.length;
export const STEPS = grid.steps;
export const AHEAD = grid.ahead;
const EPS = 1e-9;
const sum = (a: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
export const HYDRO_CAP = sum(grid.hydro);
export const STORE_CAP = sum(grid.storage);

export type EventKind = "cold" | "wind" | "link" | "heat";
export interface DayEvent { kind: EventKind; begin: number; end: number; known: number; size: number; link: number }

/** One day. Arrays are [half hour * 12 + region] in GW. */
export interface Day {
  demand: Float64Array; nuclear: Float64Array; wind: Float64Array; solar: Float64Array; river: Float64Array; bio: Float64Array;
  derate: Float64Array; // [48]
  aheadDerate: Float64Array; // [48] lowest link factor in the 8-hour forecast
  ahead: Float64Array; // [48 * 16 * 2] need forecast, north and south
  events: DayEvent[];
  water: number;
  start: number[];
}

export interface State {
  t: number; lever: Float64Array; water: number; stored: number;
  open: Uint8Array; lock: Int32Array; hot: Int32Array; cut: Uint8Array; load: Float64Array;
}

/** One half hour, in GW unless said otherwise. */
export interface Info {
  demand: Float64Array; dark: Float64Array; planned: Float64Array; gas: Float64Array; imports: Float64Array; hydro: Float64Array;
  storage: Float64Array; reserve: Float64Array; export: Float64Array; fixed: Float64Array; spilled: Float64Array;
  flow: Float64Array; load: Float64Array; live: Uint8Array; tripped: Uint8Array;
  waves: number[][]; // links that tripped together, in the order of the cascade
  cost: number; co2: number; bill: number;
}

export interface Action { target: ArrayLike<number>; toggle: number; cut: number }

export const failedAt = (day: Day, t: number, link: number) => day.events.some((e) => e.kind === "link" && e.link === link && t >= e.begin && t < e.end);

export function start(day: Day): State {
  return {
    t: 0, lever: Float64Array.from(day.start), water: day.water, stored: grid.storeGwh * grid.storeStart,
    open: new Uint8Array(L), lock: new Int32Array(L), hot: new Int32Array(L), cut: new Uint8Array(N), load: new Float64Array(L),
  };
}

/** For every region, the lowest region it is connected to. */
export function islands(live: Uint8Array): Int32Array {
  const root = Int32Array.from({ length: N }, (_, i) => i);
  for (let changed = true; changed; ) {
    changed = false;
    for (let l = 0; l < L; l++) if (live[l]) {
      const [a, b] = grid.links[l], low = Math.min(root[a], root[b]);
      if (root[a] !== low || root[b] !== low) { root[a] = root[b] = low; changed = true; }
    }
  }
  return root;
}

/** DC power flow. `net` must sum to zero in every island; the first region of each island is its reference. */
export function powerFlow(live: Uint8Array, net: Float64Array, root = islands(live)): Float64Array {
  const w = N + 1, m = new Float64Array(N * w);
  for (let l = 0; l < L; l++) if (live[l]) {
    const [a, b] = grid.links[l], s = grid.susceptance[l];
    m[a * w + a] += s; m[b * w + b] += s; m[a * w + b] -= s; m[b * w + a] -= s;
  }
  for (let i = 0; i < N; i++) { if (root[i] === i) m[i * w + i] += 1; m[i * w + N] = net[i]; }
  for (let c = 0; c < N; c++) {
    let p = c;
    for (let r = c + 1; r < N; r++) if (Math.abs(m[r * w + c]) > Math.abs(m[p * w + c])) p = r;
    if (p !== c) for (let k = c; k < w; k++) { const x = m[c * w + k]; m[c * w + k] = m[p * w + k]; m[p * w + k] = x; }
    for (let r = c + 1; r < N; r++) {
      const f = m[r * w + c] / m[c * w + c];
      if (f) for (let k = c; k < w; k++) m[r * w + k] -= f * m[c * w + k];
    }
  }
  const angle = new Float64Array(N);
  for (let r = N - 1; r >= 0; r--) {
    let x = m[r * w + N];
    for (let k = r + 1; k < N; k++) x -= m[r * w + k] * angle[k];
    angle[r] = x / m[r * w + r];
  }
  const flow = new Float64Array(L);
  for (let l = 0; l < L; l++) if (live[l]) flow[l] = grid.susceptance[l] * (angle[grid.links[l][0]] - angle[grid.links[l][1]]);
  return flow;
}

const ratio = (a: number, b: number) => (b > EPS ? a / Math.max(b, EPS) : 0);
const clamp = (x: number, a: number, b: number) => Math.min(Math.max(x, a), b);

export function step(state: State, day: Day, action: Action): { state: State; info: Info } {
  const t = state.t, row = t * N;
  const vec = () => new Float64Array(N);
  const failed = Uint8Array.from({ length: L }, (_, l) => +failedAt(day, t, l));

  // Switches. A tripped or failed link does not answer.
  const lock = state.lock.map((x) => Math.max(x - 1, 0));
  const open = state.open.slice(), cuts = state.cut.slice();
  const acts = action.toggle >= 0 && lock[action.toggle] === 0 && !failed[action.toggle];
  if (acts) open[action.toggle] ^= 1;
  if (action.cut >= 0) cuts[action.cut] ^= 1;

  // Levers move at a limited speed, and hydro and storage cannot use energy they do not have.
  const lever = state.lever.map((x, k) => x + clamp(clamp(action.target[k], grid.leverLow[k], 1) - x, -grid.ramp[k], grid.ramp[k]));
  lever[4] = Math.min(lever[4], state.water / (HYDRO_CAP * grid.stepH));
  const cap = STORE_CAP * grid.stepH;
  lever[5] = clamp(lever[5], -(grid.storeGwh - state.stored) / (cap * grid.storeEff), state.stored / cap);

  const gas = vec(), imports = vec(), hydro = vec(), storage = vec(), demand = vec(), planned = vec(), asked = vec(), fixed = vec(), green = vec();
  for (let i = 0; i < N; i++) {
    gas[i] = lever[0] * grid.leverCap[0][i] + lever[1] * grid.leverCap[1][i];
    imports[i] = lever[2] * grid.leverCap[2][i] + lever[3] * grid.leverCap[3][i];
    hydro[i] = lever[4] * grid.hydro[i];
    storage[i] = lever[5] * grid.storage[i];
    demand[i] = day.demand[row + i];
    planned[i] = demand[i] * cuts[i] * grid.cutShare;
    asked[i] = demand[i] - planned[i];
    fixed[i] = day.nuclear[row + i] + day.river[row + i] + day.bio[row + i];
    green[i] = day.wind[row + i] + day.solar[row + i];
  }

  // Balance, flow, trip, and again until nothing trips.
  const live = Uint8Array.from({ length: L }, (_, l) => +!(open[l] || lock[l] > 0 || failed[l]));
  const tripped = new Uint8Array(L), waves: number[][] = [];
  const filling = vec(), giving = vec(), reserve = vec(), dark = vec(), sold = vec(), keep = vec(), keepGreen = vec(), net = vec();
  let flow: Float64Array = new Float64Array(L);
  for (let turn = 0; ; turn++) {
    const root = islands(live);
    for (let r = 0; r < N; r++) {
      if (root[r] !== r) continue;
      let need = 0, fill = 0, give = 0, fix = 0, grn = 0, ctl = 0, resv = 0, exp = 0;
      for (let i = r; i < N; i++) if (root[i] === r) {
        need += asked[i]; fill += Math.max(-storage[i], 0); give += Math.max(storage[i], 0); fix += fixed[i]; grn += green[i];
        ctl += gas[i] + imports[i] + hydro[i]; resv += grid.reserve[i]; exp += grid.exports[i];
      }
      const gap = need + fill - fix - grn - ctl - give;
      // Short of power: stop filling the storage, then the emergency reserve, then homes go dark.
      let short = Math.max(gap, 0);
      const stop = Math.min(short, fill); short -= stop;
      const use = Math.min(short, resv);
      // Too much power: export, turn down wind and sun, then everything else.
      let extra = Math.max(-gap, 0);
      const sell = Math.min(extra, exp); extra -= sell;
      const turned = Math.min(extra, grn); extra -= turned;
      const f = 1 - ratio(stop, fill), u = ratio(use, resv), d = ratio(short - use, need), x = ratio(sell, exp);
      const kg = 1 - ratio(turned, grn), k = 1 - ratio(extra, fix + ctl + give);
      for (let i = r; i < N; i++) if (root[i] === r) {
        filling[i] = Math.max(-storage[i], 0) * f; giving[i] = Math.max(storage[i], 0) * k;
        reserve[i] = grid.reserve[i] * u; dark[i] = asked[i] * d; sold[i] = grid.exports[i] * x; keep[i] = k; keepGreen[i] = kg;
        net[i] = (fixed[i] + gas[i] + imports[i] + hydro[i]) * k + green[i] * kg + giving[i] + reserve[i] - (asked[i] - dark[i]) - filling[i] - sold[i];
      }
    }
    flow = powerFlow(live, net, root);
    const wave: number[] = [];
    for (let l = 0; l < L; l++) if (live[l]) {
      const load = Math.abs(flow[l]) / (grid.limit[l] * day.derate[t]);
      if (load > grid.tripNow || (load > 1 && state.hot[l] >= grid.tripAfter)) wave.push(l);
    }
    if (turn === grid.maxRounds || !wave.length) break;
    for (const l of wave) { live[l] = 0; tripped[l] = 1; }
    waves.push(wave);
  }

  const load = flow.map((f, l) => f / (grid.limit[l] * day.derate[t]));
  const spilled = vec(), out = vec();
  for (let i = 0; i < N; i++) {
    spilled[i] = (1 - keep[i]) * (fixed[i] + gas[i] + imports[i] + hydro[i]) + (1 - keepGreen[i]) * green[i];
    gas[i] *= keep[i]; imports[i] *= keep[i]; hydro[i] *= keep[i];
    out[i] = giving[i] - filling[i]; dark[i] += planned[i]; fixed[i] += green[i];
  }
  const stored = clamp(state.stored + grid.stepH * (grid.storeEff * sum(filling) - sum(giving)), 0, grid.storeGwh);
  const mwh = (a: Float64Array) => sum(a) * grid.stepH * 1000;
  const c = grid.cost;
  let cost = mwh(gas) * c.gas + mwh(imports) * c.imports + mwh(hydro) * c.hydro + mwh(reserve) * c.reserve + mwh(sold) * c.export + (acts ? grid.switchCost : 0);
  if (t === STEPS - 1) cost += (grid.storeGwh * grid.storeStart - stored) * 1000 * c.stored; // storage must be paid back
  const co2 = mwh(gas) * grid.co2.gas + mwh(imports) * grid.co2.imports + mwh(reserve) * grid.co2.reserve;
  const bill = cost + co2 * grid.co2Price + mwh(dark) * c.dark;

  return {
    state: {
      t: t + 1, lever, water: Math.max(state.water - sum(hydro) * grid.stepH, 0), stored, open,
      lock: lock.map((x, l) => (tripped[l] ? grid.lockSteps + 1 : x)),
      hot: state.hot.map((x, l) => (Math.abs(load[l]) > 1 ? x + 1 : 0)), cut: cuts, load,
    },
    info: { demand, dark, planned, gas, imports, hydro, storage: out, reserve, export: sold, fixed, spilled, flow, load, live, tripped, waves, cost, co2, bill },
  };
}
