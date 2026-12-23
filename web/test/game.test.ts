// Daily challenge, wording, and the review after the game.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { DAY_BYTES, unpack } from "../src/days";
import { challenge, today, type Entry } from "../src/library";
import { agent, doNothing, guarded, rule } from "../src/policies";
import { difference, review, worstFailure } from "../src/review";
import { play, repeat, totals } from "../src/run";
import { K, N, STEPS } from "../src/sim";
import { clock, homes, percent } from "../src/words";

const read = (p: string) => readFileSync(new URL(p, import.meta.url));
const list: Entry[] = JSON.parse(read("../public/days/index.json").toString());
const open = (e: Entry) => { const b = read(`../public/days/${e.id}.bin`); expect(b.length).toBe(DAY_BYTES); return unpack(b.buffer.slice(b.byteOffset, b.byteOffset + b.length) as ArrayBuffer, 0, e); };
const ai = guarded(agent(JSON.parse(read("../public/agent.json").toString())));

describe("daily challenge", () => {
  it("changes at midnight in Paris and is the same for everybody", () => {
    expect(today(new Date("2026-12-23T22:59:00Z")).iso).toBe("2026-12-23");
    expect(today(new Date("2026-12-23T23:01:00Z")).iso).toBe("2026-12-24");
    expect(today(new Date("2026-12-23T12:00:00Z")).number).toBe(1);
    expect(today(new Date("2027-03-29T12:00:00Z")).number).toBe(97); // across the change to summer time
  });
  it("uses every day once before repeating", () => {
    const seen = new Set(list.map((_, i) => challenge(list, i + 1).id));
    expect(seen.size).toBe(list.length);
  });
});

it("says numbers plainly", () => {
  expect([clock(0), clock(37), clock(48)]).toEqual(["00:00", "18:30", "00:00"]);
  expect([homes(0), homes(0.25), homes(1.25), homes(12.4)]).toEqual(["0", "250,000", "1.3 million", "12 million"]);
  expect([percent(1), percent(0.99999), percent(0.9789)]).toEqual(["100%", "99.9%", "97.8%"]);
});

it("day files hold plausible French days", () => {
  for (const e of list.slice(0, 20)) {
    const d = open(e), noon = d.demand.slice(24 * N, 25 * N).reduce((a, b) => a + b, 0);
    expect(noon).toBeGreaterThan(30); expect(noon).toBeLessThan(110);
  }
});

describe("published results can be replayed", () => {
  it("the bills on the site come out of the browser simulator", () => {
    for (const e of list.filter((_, i) => i % 12 === 0)) {
      if (!e.results) continue;
      const day = open(e);
      for (const [name, policy] of [["nothing", doNothing], ["rule", rule], ["checked", ai]] as const) {
        const bill = totals(play(day, policy).infos).bill;
        expect(Math.abs(bill / e.results[name].bill - 1), `${name} on ${e.id}`).toBeLessThan(1e-3);
      }
    }
  });
});

describe("review", () => {
  const day = open(list[2]), mine = play(day, rule), theirs = play(day, ai);
  it("replaying the orders gives the same day", () => {
    expect(totals(repeat(day, mine.actions).infos)).toEqual(totals(mine.infos));
  });
  it("finds nothing to say when both played alike", () => {
    expect(review(day, theirs, ai, theirs).filter((m) => m.title !== "Closest call")).toEqual([]);
  });
  it("quotes effects that are true", () => {
    // the gain it reports for a half hour equals the difference between two full replays
    const lazy = play(day, doNothing), moments = review(day, lazy, ai, theirs), costly = moments.find((m) => m.title === "A costly half hour");
    expect(costly).toBeDefined();
    const t = costly!.t, end = (s: number) => totals([...lazy.infos.slice(0, s), ...play(day, ai, lazy.states[s]).infos]).bill;
    const said = costly!.text.match(/added €(-?[\d.]+) M/)![1];
    expect(Math.abs((s => (s >= 9.95e6 ? Math.round(s / 1e6) : +(s / 1e6).toFixed(1)))(end(t + 1) - end(t)) - +said)).toBeLessThan(0.11);
  });
  it("reports the worst single failure", () => {
    const r = worstFailure(day, mine);
    expect(r.t).toBeLessThan(STEPS); expect(r.dark).toBeGreaterThanOrEqual(0);
  });
  it("describes a different lever", () => {
    const a = { target: new Array(K).fill(0.5), toggle: -1, cut: -1 }, b = { ...a, target: [1, 0.5, 0.5, 0.5, 0.5, 0.5] };
    expect(difference(a, b, new Array(K).fill(0.5))).toContain("asked more of gas, north");
  });
});
