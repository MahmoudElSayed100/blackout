// Reads the days written by blackout/pack.py.
import { AHEAD, N, STEPS, type Day, type DayEvent } from "./sim";

export interface DayMeta { water: number; start: number[]; events: DayEvent[] }
export const DAY_BYTES = 2 * (6 * STEPS * N + 2 * STEPS + STEPS * AHEAD * 2);

export function unpack(buffer: ArrayBuffer, offset: number, meta: DayMeta): Day {
  const raw = new Int16Array(buffer, offset, DAY_BYTES / 2);
  let at = 0;
  const take = (n: number, scale: number) => { const out = Float64Array.from(raw.subarray(at, at + n), (x) => x / scale); at += n; return out; };
  const [demand, nuclear, wind, solar, river, bio] = Array.from({ length: 6 }, () => take(STEPS * N, 1000));
  return { demand, nuclear, wind, solar, river, bio, derate: take(STEPS, 1e4), aheadDerate: take(STEPS, 1e4), ahead: take(STEPS * AHEAD * 2, 200), events: meta.events, water: meta.water, start: meta.start };
}
