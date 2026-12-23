export interface Section { id: string; label?: string; layout?: "scatter" | "grid" | "clusters" | "ball" }
export interface Command { help?: string; run(arg: string, terminal: { close(): void }): string | void }
export type Commands = Record<string, Command>;
export interface Options {
  project: string;
  sections?: Section[];
  repo?: string;
  commands?: Commands | (() => Commands);
  quips?: string[];
  Lenis?: unknown;
}
export interface Theme { get(): "light" | "dark"; set(next: "light" | "dark", from?: Element): void; restore(): void }
export interface Kit {
  glide(el: Element | null | undefined, options?: { centred?: boolean }): void;
  openTerminal(): void;
  closeTerminal(): void;
  theme: Theme;
  destroy(): void;
}
export const theme: Theme;
export function still(): boolean;
export function mount(options: Options): Kit;
