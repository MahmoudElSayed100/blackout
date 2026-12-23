// The published test days: one small file each, loaded when it is played.
import { DAY_BYTES, unpack, type DayMeta } from "./days";
import type { Day } from "./sim";

export interface Score { dark: number; worst: number; cost: number; co2: number; bill: number }
export interface Entry extends DayMeta { id: string; peak: number; results?: Record<"nothing" | "rule" | "optimiser" | "agent" | "checked", Score> }

let index: Promise<Entry[]> | null = null;
const get = async (path: string) => { const r = await fetch(path); if (!r.ok) throw new Error(`${path}: ${r.status}`); return r; };
export const entries = () => (index ??= get("days/index.json").then((r) => r.json()).catch((e) => { index = null; throw e; }));

export async function load(entry: Entry): Promise<Day> {
  const buffer = await (await get(`days/${entry.id}.bin`)).arrayBuffer();
  if (buffer.byteLength !== DAY_BYTES) throw new Error("damaged day file");
  return unpack(buffer, 0, entry);
}

/** Today's date in Paris, and the number of the challenge. Everybody gets the same day. */
export function today(now = new Date()): { iso: string; number: number } {
  const iso = new Intl.DateTimeFormat("en-CA", { timeZone: "Europe/Paris", year: "numeric", month: "2-digit", day: "2-digit" }).format(now);
  return { iso, number: Math.max(Math.round((Date.parse(iso) - Date.parse("2026-12-22")) / 864e5), 1) };
}
/** Walks through all days in a mixed order before any comes back: the step has no common factor with the length. */
export function challenge(list: Entry[], number: number): Entry {
  const gcd = (a: number, b: number): number => (b ? gcd(b, a % b) : a);
  let stride = Math.floor(list.length * 0.382) || 1;
  while (gcd(stride, list.length) !== 1) stride++;
  return list[(number * stride) % list.length];
}
export const hardness = (e: Entry) => (e.peak > 28 ? "brutal" : e.peak > 22 ? "hard" : e.peak > 16 ? "demanding" : "steady");
