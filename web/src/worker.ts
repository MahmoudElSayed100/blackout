// Heavy work off the main thread: the AI's day, and the review after the game.
import { agent, guarded, type Policy } from "./policies";
import { play, repeat } from "./run";
import { review } from "./review";
import type { Action, Day } from "./sim";

let ai: Promise<Policy> | null = null;
export type Ask = { id: number; day: Day; weights: string; mine?: Action[] };

onmessage = async ({ data }: MessageEvent<Ask>) => {
  try {
    ai ??= fetch(data.weights).then((r) => { if (!r.ok) throw new Error(`agent: ${r.status}`); return r.json(); }).then(agent);
    const checks: number[] = [], inner = await ai;
    const theirs = play(data.day, guarded(inner, (t) => checks.push(t)));
    const moments = data.mine && review(data.day, repeat(data.day, data.mine), guarded(inner), theirs);
    postMessage({ id: data.id, actions: theirs.actions.map((a) => ({ ...a, target: Array.from(a.target) })), checks, moments });
  } catch (e) {
    ai = null;
    postMessage({ id: data.id, error: String(e) });
  }
};
