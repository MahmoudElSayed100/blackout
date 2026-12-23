// How numbers and names are said. 1 GW is counted as one million homes (see grid.json).
import { G, L, N } from "./sim";

export const clock = (t: number) => `${String(Math.floor(t / 2) % 24).padStart(2, "0")}:${t % 2 ? "30" : "00"}`;
export const regionName = (i: number) => G.regions[i].name;
const SHORT: Record<string, string> = { HDF: "Hauts-de-France", NOR: "Normandie", IDF: "Paris region", GES: "Grand Est", BRE: "Bretagne", PDL: "Pays de la Loire", CVL: "Centre", BFC: "Bourgogne", NAQ: "Aquitaine", ARA: "Rhône-Alpes", OCC: "Occitanie", PAC: "Provence" };
export const shortName = (i: number) => SHORT[G.regions[i].code];
export const linkName = (l: number) => `${shortName(G.links[l][0])} – ${shortName(G.links[l][1])}`;
export const gw = (x: number) => `${x.toFixed(1)} GW`;
/** GW without power -> homes. */
export function homes(x: number): string {
  const n = x * G.homesPerGw;
  if (n >= 9.95e6) return `${Math.round(n / 1e6)} million`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} million`;
  if (n >= 1000) return `${Math.round(n / 1000)},000`;
  return n < 1 ? "0" : "under 1,000";
}
export const euros = (x: number) => (Math.abs(x) >= 9.95e6 ? `€${Math.round(x / 1e6)} M` : `€${(x / 1e6).toFixed(1)} M`);
export const percent = (x: number) => (x >= 1 ? "100%" : x > 0.9995 ? "99.9%" : `${(Math.floor(x * 1000) / 10).toFixed(1)}%`);
export const date = (iso: string, long = true) =>
  new Date(iso + "T12:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: long ? "long" : "short", year: "numeric", timeZone: "UTC" });
export const LEVERS = ["Gas, north", "Gas, south", "Imports, north", "Imports, south", "Dams", "Storage"];
export const all = { regions: Array.from({ length: N }, (_, i) => i), links: Array.from({ length: L }, (_, i) => i) };
