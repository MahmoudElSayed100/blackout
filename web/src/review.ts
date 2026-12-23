// After the game: where did the two runs part, and what did each choice cause? Every number here comes from running the day again.
import { type Policy } from "./policies";
import { play, totals, type Run } from "./run";
import { G, K, L, STEPS, step, type Action, type Day } from "./sim";
import { clock, euros, homes, LEVERS, linkName, shortName } from "./words";

export interface Moment { t: number; title: string; text: string; good?: boolean }
export interface Risk { t: number; link: number; dark: number; also: number[] }

const LEVER_GW = G.leverCap.map((row) => row.reduce((a, b) => a + b, 0));

/** What the AI would do differently in the same situation, in words. */
export function difference(mine: Action, theirs: Action, from: ArrayLike<number>): string {
  const parts: string[] = [];
  if (theirs.toggle !== mine.toggle) parts.push(theirs.toggle >= 0 ? `switched ${linkName(theirs.toggle)}` : `left ${linkName(mine.toggle)} alone`);
  if (theirs.cut !== mine.cut) parts.push(theirs.cut >= 0 ? `changed the planned cut in ${shortName(theirs.cut)}` : `not touched the planned cut in ${shortName(mine.cut)}`);
  const reach = (a: Action, k: number) => Math.min(Math.max(a.target[k] - from[k], -G.ramp[k]), G.ramp[k]) * LEVER_GW[k];
  const gaps = Array.from({ length: K }, (_, k) => ({ k, d: reach(theirs, k) - reach(mine, k) })).sort((a, b) => Math.abs(b.d) - Math.abs(a.d));
  for (const { k, d } of gaps.slice(0, 2)) if (Math.abs(d) > 0.15) parts.push(`${d > 0 ? "asked more of" : "asked less of"} ${LEVERS[k].toLowerCase()} (${d > 0 ? "+" : "−"}${Math.abs(d).toFixed(1)} GW)`);
  return parts.slice(0, 2).join(" and ") || "made almost the same choice";
}

/** The single link failure that would have hurt most, half hour by half hour ("N-1" in the trade). */
export function worstFailure(day: Day, run: Run): Risk {
  let worst: Risk = { t: 0, link: -1, dark: 0, also: [] };
  for (let t = 0; t < STEPS; t++) {
    const base = run.infos[t].dark.reduce((a, b) => a + b, 0);
    for (let l = 0; l < L; l++) {
      if (!run.infos[t].live[l]) continue;
      const view = { ...day, events: [...day.events, { kind: "link" as const, begin: t, end: t + 1, known: t, size: 0, link: l }] };
      const { info } = step(run.states[t], view, run.actions[t]), dark = info.dark.reduce((a, b) => a + b, 0) - base;
      if (dark > worst.dark) worst = { t, link: l, dark, also: info.waves.flat().filter((x) => !run.infos[t].tripped[x]) };
    }
  }
  return worst;
}

export function review(day: Day, mine: Run, ai: Policy, theirs: Run): Moment[] {
  // Hand the grid to the AI at every half hour in turn and see how the day ends.
  const before = [0], darkBefore = [0];
  mine.infos.forEach((i, t) => { before.push(before[t] + i.bill); darkBefore.push(darkBefore[t] + i.dark.reduce((a, b) => a + b, 0) * G.stepH); });
  const hand = Array.from({ length: STEPS + 1 }, (_, s) => {
    const rest = s < STEPS ? totals(play(day, ai, mine.states[s]).infos) : { bill: 0, dark: 0 };
    return { bill: before[s] + rest.bill, dark: darkBefore[s] + rest.dark };
  });
  const out: Moment[] = [], end = hand[STEPS], lost = end.dark - hand[0].dark;
  if (lost > 0.1) {
    let s = 0;
    for (let k = 1; k <= STEPS; k++) if (hand[k].dark - hand[0].dark < 0.3 * lost) s = k;
    if (s < STEPS && s > 0) out.push({ t: s, title: "Last good chance", text: `If the AI had taken over at ${clock(s)}, ${homes(end.dark - hand[s].dark)} fewer home-hours would have gone dark. After that it was mostly too late.` });
  }
  const effect = (t: number) => hand[t + 1].bill - hand[t].bill;
  const order = Array.from({ length: STEPS }, (_, t) => t).sort((a, b) => effect(b) - effect(a)), used: number[] = [];
  for (const t of order) {
    if (used.length === 2 || effect(t) < 0.3e6) break;
    if (used.some((u) => Math.abs(u - t) < 4)) continue;
    used.push(t);
    const own = ai(mine.states[t], day), d = hand[t + 1].dark - hand[t].dark;
    out.push({ t, title: "A costly half hour", text: `In your place the AI would have ${difference(mine.actions[t], own, mine.states[t].lever)}. Your choice here added ${euros(effect(t))} to the day${d > 0.05 ? `, ${homes(d)} home-hours in the dark included` : ""}.` });
  }
  const best = order[order.length - 1];
  if (effect(best) < -0.3e6) {
    const own = ai(mine.states[best], day);
    out.push({ t: best, good: true, title: "You beat the AI here", text: `The AI would have ${difference(mine.actions[best], own, mine.states[best].lever)}. Your choice saved ${euros(-effect(best))}.` });
  }
  const say = (r: Risk) => `${homes(r.dark)} homes${r.also.length ? `, after ${r.also.length} more link${r.also.length > 1 ? "s" : ""} tripped` : ""}`;
  const a = worstFailure(day, mine), b = worstFailure(day, theirs);
  if (a.dark > 0.05) out.push({ t: a.t, title: "Closest call", text: `At ${clock(a.t)}, losing ${linkName(a.link)} would have cut ${say(a)}. The AI's most fragile moment was ${b.dark > 0.05 ? `${clock(b.t)}: ${say(b)}` : "harmless"}.` });
  return out.sort((x, y) => x.t - y.t);
}
