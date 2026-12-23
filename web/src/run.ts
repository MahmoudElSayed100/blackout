// Whole days: play a policy, repeat a list of actions, and add up what it cost.
import type { Policy } from "./policies";
import { G, STEPS, start, step, type Action, type Day, type Info, type State } from "./sim";

export interface Run { states: State[]; infos: Info[]; actions: Action[] }
export interface Totals { dark: number; worst: number; worstAt: number; demand: number; cost: number; co2: number; bill: number; trips: number }

const sum = (a: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
export const darkNow = (i: Info) => sum(i.dark);

export function play(day: Day, choose: Policy, from: State = start(day)): Run {
  const run: Run = { states: [from], infos: [], actions: [] };
  for (let t = from.t; t < STEPS; t++) {
    const state = run.states[run.states.length - 1], action = choose(state, day), next = step(state, day, action);
    run.actions.push(action); run.states.push(next.state); run.infos.push(next.info);
  }
  return run;
}
export const repeat = (day: Day, actions: Action[]) => play(day, (s) => actions[s.t]);

export function totals(infos: Info[]): Totals {
  const out = { dark: 0, worst: 0, worstAt: 0, demand: 0, cost: 0, co2: 0, bill: 0, trips: 0 };
  infos.forEach((i, t) => {
    const d = darkNow(i);
    out.dark += d * G.stepH; out.demand += sum(i.demand) * G.stepH; out.cost += i.cost; out.co2 += i.co2; out.bill += i.bill; out.trips += sum(i.tripped);
    if (d > out.worst) { out.worst = d; out.worstAt = t; }
  });
  return out;
}
export const supplied = (x: Totals) => 1 - x.dark / x.demand;
