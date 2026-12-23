// The browser must do exactly what the training code does. Fixtures come from scripts/export_parity.py.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { DAY_BYTES, unpack } from "../src/days";
import { agent, doNothing, guarded, rule, type Policy } from "../src/policies";
import { L, start, step } from "../src/sim";

const at = (p: string) => new URL(p, import.meta.url);
const saved = JSON.parse(readFileSync(at("fixtures/parity.json"), "utf8"));
const bin = readFileSync(at("fixtures/parity.bin"));
const buffer = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length) as ArrayBuffer;
const learned = agent(JSON.parse(readFileSync(at("../public/agent.json"), "utf8")));
const policies: Record<string, Policy> = { nothing: doNothing, rule, agent: learned, checked: guarded(learned) };
const near = (a: ArrayLike<number>, b: number[], eps = 1e-7) => { for (let i = 0; i < b.length; i++) if (Math.abs(a[i] - b[i]) > eps) return `${i}: ${a[i]} instead of ${b[i]}`; return ""; };

describe("TypeScript and Python agree", () => {
  for (const run of saved.runs) it(`${run.policy}, day ${run.day}`, () => {
    const day = unpack(buffer, run.day * DAY_BYTES, saved.days[run.day]);
    let state = start(day);
    run.steps.forEach((want: any, t: number) => {
      const own = policies[run.policy]?.(state, day);
      if (own) {
        expect(near(own.target, want.target, 1e-6), `target at ${t}`).toBe("");
        expect([own.toggle, own.cut], `switches at ${t}`).toEqual([want.toggle, want.cut]);
      }
      const next = step(state, day, want);
      state = next.state;
      const i = next.info;
      expect(near(state.lever, want.lever), `levers at ${t}`).toBe("");
      expect(near(i.flow, want.flow, 1e-6), `flows at ${t}`).toBe("");
      expect(near(i.dark, want.dark), `dark at ${t}`).toBe("");
      expect(near(i.spilled, want.spilled), `spilled at ${t}`).toBe("");
      expect(Array.from(state.hot), `hot at ${t}`).toEqual(want.hot);
      expect(Array.from(state.lock), `lock at ${t}`).toEqual(want.lock);
      expect(i.waves.length).toBe(want.rounds);
      expect(near([state.water, state.stored, i.bill / 1e6, i.co2 / 1e3], [want.water, want.stored, want.bill / 1e6, want.co2 / 1e3])).toBe("");
    });
  });
  it("covers long cascades", () => {
    const longest = Math.max(...saved.runs.flatMap((r: any) => r.steps.map((s: any) => s.rounds)));
    expect(longest).toBeGreaterThan(3);
    expect(L).toBe(23);
  });
});
