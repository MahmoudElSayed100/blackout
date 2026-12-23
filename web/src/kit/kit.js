// elsayed.engineer design kit: header, footer, theme, cursor, background, title and terminal.
// Plain browser code with no dependencies. See DESIGN.md. Works beside any framework: everything it
// adds sits outside your app's root, and the text effects are custom elements.

const HOME = "https://elsayed.engineer/";
const THEME_KEY = "elsayed-theme"; // one key for every page on the domain, so the choice follows the visitor
const AWAY = -9999;
const NOISE = "!<>-_/[]{}=+*^?#";
const root = document.documentElement;

export const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const noise = () => NOISE[Math.floor(Math.random() * NOISE.length)];
const token = (name) => getComputedStyle(root).getPropertyValue(name).trim();
const make = (tag, props = {}, ...children) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in el ? (el[k] = v) : el.setAttribute(k, v);
  el.append(...children);
  return el;
};
/** Collects listeners and loops so that everything can be taken down again. */
function lifetime() {
  const undo = [];
  return {
    on(target, type, fn, options) {
      target.addEventListener(type, fn, options);
      undo.push(() => target.removeEventListener(type, fn, options));
    },
    loop(fn) {
      let id = requestAnimationFrame(function run(t) {
        fn(t);
        id = requestAnimationFrame(run);
      });
      undo.push(() => cancelAnimationFrame(id));
    },
    every(ms, fn) {
      const id = setInterval(fn, ms);
      undo.push(() => clearInterval(id));
    },
    add: (fn) => undo.push(fn),
    end: () => undo.splice(0).reverse().forEach((fn) => fn()),
  };
}

// ---- theme ----------------------------------------------------------------------------------------------------

export const theme = {
  get: () => (root.dataset.theme === "light" ? "light" : "dark"),
  set(next, from) {
    const change = () => {
      if (next === "light") root.dataset.theme = "light";
      else delete root.dataset.theme;
      document.querySelector('meta[name="theme-color"]')?.setAttribute("content", token("--bg"));
      window.dispatchEvent(new CustomEvent("k-theme", { detail: next }));
    };
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {} // private windows: the choice lasts for the page
    if (next === theme.get()) return;
    if (!document.startViewTransition || still() || document.hidden) return change();
    const box = from?.getBoundingClientRect();
    const x = box ? box.left + box.width / 2 : innerWidth / 2;
    const y = box ? box.top + box.height / 2 : 0;
    const far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    document
      .startViewTransition(change)
      .ready.then(() =>
        root.animate(
          { clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${far}px at ${x}px ${y}px)`] },
          { duration: 520, easing: "cubic-bezier(.3,.7,.3,1)", pseudoElement: "::view-transition-new(root)" },
        ),
      )
      .catch(() => {});
  },
  /** Applies the saved choice. Dark unless the visitor chose light. */
  restore() {
    let saved = null;
    try {
      saved = localStorage.getItem(THEME_KEY);
    } catch {}
    if (saved === "light") root.dataset.theme = "light";
    else delete root.dataset.theme;
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", token("--bg"));
  },
};

// ---- text effects, as custom elements ---------------------------------------------------------------------------

class Piece extends HTMLElement {
  connectedCallback() {
    if (this.life) return;
    this.life = lifetime();
    this.start(this.life);
  }
  disconnectedCallback() {
    this.life?.end();
    this.life = null;
  }
}

/** <k-title>Cross<b>check</b></k-title>  The name in dots; <b> is violet, <br> starts a line. */
class Title extends Piece {
  start(life) {
    if (!this.runs) {
      this.runs = [[]];
      for (const n of this.childNodes) {
        if (n.nodeName === "BR") this.runs.push([]);
        else if (n.textContent.trim()) this.runs.at(-1).push([n.textContent, n.nodeName === "B"]);
      }
      this.text = make("span", { className: "k-sr" }, ...this.childNodes);
      this.canvas = make("canvas", { ariaHidden: "true" });
      this.append(this.text, this.canvas);
    }
    const { canvas, runs } = this;
    const ctx = canvas.getContext("2d");
    const quiet = still();
    let [w, h, mx, my, dots, colours] = [0, 0, AWAY, AWAY, [], []];
    const paint = () => {
      ctx.clearRect(0, 0, w, h);
      for (const p of dots) {
        ctx.fillStyle = colours[p.b * 2 + (Math.hypot(p.x - p.hx, p.y - p.hy) > 6)];
        ctx.fillRect(p.x, p.y, 2, 2);
      }
    };
    const recolour = () => {
      colours = [token("--text"), token("--title-away"), token("--violet"), token("--title-accent-away")];
      if (quiet) paint();
    };
    const build = () => {
      const probe = make("canvas");
      const p = probe.getContext("2d", { willReadFrequently: true });
      const font = (s) => (p.font = `700 ${s}px "Space Grotesk", sans-serif`);
      const wide = (run) => run.reduce((sum, [t]) => sum + p.measureText(t).width, 0);
      const room = Math.min(this.clientWidth, 820);
      if (!room) return; // hidden, or its styles are not here yet: the observer below calls again
      font(100);
      const fs = Math.min(96, (98 * room) / Math.max(...runs.map(wide)));
      font(fs);
      w = Math.ceil(Math.max(...runs.map(wide))) + 4;
      h = Math.round(fs * (1.18 * runs.length + 0.12));
      probe.width = w;
      probe.height = h;
      font(fs);
      p.textBaseline = "middle";
      const step = fs > 70 ? 4 : 3;
      const old = dots;
      dots = [];
      for (const accent of [false, true]) {
        p.clearRect(0, 0, w, h);
        runs.forEach((run, i) => {
          let x = 0;
          for (const [t, b] of run) {
            if (b === accent) p.fillText(t, x, fs * (0.62 + 1.18 * i));
            x += p.measureText(t).width;
          }
        });
        const { data } = p.getImageData(0, 0, w, h);
        for (let y = 0; y < h; y += step)
          for (let x = 0; x < w; x += step) {
            if (data[(y * w + x) * 4 + 3] < 129) continue;
            const was = old[dots.length];
            dots.push({
              x: quiet ? x : (was?.x ?? w / 2 + (Math.random() - 0.5) * w * 2.4),
              y: quiet ? y : (was?.y ?? h / 2 + (Math.random() - 0.5) * 1600),
              vx: 0, vy: 0, hx: x, hy: y, b: Number(accent),
            });
          }
      }
      const ratio = Math.min(devicePixelRatio, 2);
      canvas.width = w * ratio;
      canvas.height = h * ratio;
      canvas.style.cssText = `width:${w}px;height:${h}px`;
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
      recolour();
    };
    const reach = (x, y) => {
      const box = canvas.getBoundingClientRect();
      [mx, my] = [x - box.left, y - box.top];
    };
    const away = () => (mx = my = AWAY);
    life.on(window, "k-theme", recolour);
    life.on(window, "pointermove", (e) => e.pointerType !== "touch" && reach(e.clientX, e.clientY));
    life.on(window, "touchmove", (e) => reach(e.touches[0].clientX, e.touches[0].clientY), { passive: true });
    life.on(window, "touchend", away);
    life.on(root, "mouseleave", away);
    // Safari can run this before the stylesheet arrives. The title then has no width and no font, so it is
    // built when it first gets a width, and again whenever that changes.
    let width = 0;
    const sized = new ResizeObserver(() => {
      if (!this.clientWidth || this.clientWidth === width) return;
      width = this.clientWidth;
      document.fonts
        .load('700 40px "Space Grotesk"')
        .catch(() => {})
        .then(() => this.life === life && build());
    });
    sized.observe(this);
    life.add(() => sized.disconnect());
    if (quiet) return;
    life.loop(() => {
      if (!dots.length || canvas.getBoundingClientRect().bottom < 0) return;
      for (const p of dots) {
        const [dx, dy] = [p.x - mx, p.y - my];
        const d = Math.hypot(dx, dy);
        if (d < 60 && d > 0.1) {
          p.vx += (dx / d) * 2.6;
          p.vy += (dy / d) * 2.6;
        }
        p.vx = (p.vx + (p.hx - p.x) * 0.04) * 0.87;
        p.vy = (p.vy + (p.hy - p.y) * 0.04) * 0.87;
        p.x += p.vx;
        p.y += p.vy;
      }
      paint();
    });
  }
}

/** <k-decode>Heading</k-decode>  Resolves out of noise when first seen. Screen readers get plain text at once. */
class Decode extends Piece {
  start(life) {
    if (still() || this.done) return;
    const words = this.textContent;
    const show = make("span", { ariaHidden: "true" }, words);
    this.replaceChildren(make("span", { className: "k-sr" }, words), show);
    const seen = new IntersectionObserver(
      ([e]) => {
        if (!e.isIntersecting) return;
        seen.disconnect();
        this.done = true;
        const start = performance.now();
        let id = requestAnimationFrame(function step(now) {
          const known = Math.floor((words.length * (now - start)) / 900);
          show.textContent = [...words].map((c, i) => (c === " " || i < known ? c : noise())).join("");
          if (known < words.length) id = requestAnimationFrame(step);
        });
        life.add(() => (cancelAnimationFrame(id), (show.textContent = words)));
      },
      { threshold: 0.18 },
    );
    seen.observe(show);
    life.add(() => seen.disconnect());
  }
}

/** <k-typed lines="first|second"></k-typed>  Decorative, so never the only place for information. */
class Typed extends Piece {
  start(life) {
    const lines = this.getAttribute("lines").split("|");
    const text = make("span", {}, still() ? lines[0] : "");
    this.setAttribute("aria-hidden", "true");
    this.replaceChildren(text, make("i", { className: "k-caret" }));
    if (still()) return;
    let [line, at, erasing, id] = [0, 0, false, 0];
    const tick = () => {
      at = erasing ? Math.max(at - 3, 0) : at + 1;
      text.textContent = lines[line].slice(0, at);
      let wait = erasing ? 16 : 42;
      if (!erasing && at === lines[line].length) [erasing, wait] = [true, 2100];
      else if (erasing && at === 0) [erasing, line, wait] = [false, (line + 1) % lines.length, 300];
      id = setTimeout(tick, wait);
    };
    id = setTimeout(tick, 900);
    life.add(() => clearTimeout(id));
  }
}

/** <k-glitch>// TAG</k-glitch>  A short burst every few seconds. */
class Glitch extends Piece {
  start(life) {
    if (still()) return;
    const words = (this.words ??= this.textContent);
    this.querySelectorAll("i").forEach((i) => i.remove());
    const layers = [0, 1].map(() => make("i", { ariaHidden: "true" }, words));
    this.append(...layers);
    let burst = 0;
    const jitter = () => `${(Math.random() * 7 - 3.5).toFixed(1)}px`;
    life.every(4200, () => {
      let n = 0;
      clearInterval(burst);
      burst = setInterval(() => {
        const cut = Math.random() * 60;
        layers.forEach((el, i) => {
          const top = i ? 60 - cut : cut;
          el.style.cssText = `opacity:.9;transform:translate(${jitter()},${jitter()});clip-path:inset(${top}% 0 ${Math.max(60 - top, 5)}% 0)`;
        });
        if (++n > 8) {
          clearInterval(burst);
          layers.forEach((el) => (el.style.cssText = ""));
        }
      }, 42);
    });
    life.add(() => clearInterval(burst));
  }
}

for (const [name, type] of [["k-title", Title], ["k-decode", Decode], ["k-typed", Typed], ["k-glitch", Glitch]])
  if (!customElements.get(name)) customElements.define(name, type);

// ---- background -------------------------------------------------------------------------------------------------

function network(life, sections) {
  const canvas = make("canvas", { className: "k-net", ariaHidden: "true" });
  const scan = make("div", { className: "k-scan", ariaHidden: "true" });
  document.body.prepend(canvas, scan);
  life.add(() => (canvas.remove(), scan.remove()));
  const ctx = canvas.getContext("2d");
  const N = innerWidth < 640 ? 60 : 100;
  const REACH = 110;
  let [w, h, layout, dim, mx, my, layouts, line, dot, near] = [0, 0, "scatter", 0, AWAY, AWAY, {}, "", "", ""];
  const nodes = Array.from({ length: N }, () => ({
    x: Math.random() * innerWidth, y: Math.random() * innerHeight, ph: Math.random() * 6.283, sp: 0.5 + Math.random() * 0.8,
  }));
  const arrange = () => {
    const each = (f) => Array.from({ length: N }, (_, i) => f(i));
    const round = (cx, cy, r, squash = 1) => {
      const a = Math.random() * 6.283;
      return [cx + Math.cos(a) * r, cy + Math.sin(a) * r * squash];
    };
    const cols = Math.ceil(Math.sqrt((N * w) / h));
    const rows = Math.ceil(N / cols);
    const least = Math.min(w, h);
    const centres = [[0.22, 0.32], [0.5, 0.68], [0.78, 0.3]];
    const jig = () => (Math.random() - 0.5) * 8;
    layouts = {
      scatter: each(() => [Math.random() * w, Math.random() * h]),
      grid: each((i) => [(w / (cols + 1)) * ((i % cols) + 1) + jig(), (h / (rows + 1)) * (Math.floor(i / cols) + 1) + jig()]),
      clusters: each((i) => round(w * centres[i % 3][0], h * centres[i % 3][1], 20 + Math.random() * least * 0.13, 0.75)),
      ball: each(() => round(w / 2, h * 0.45, 10 + Math.random() * least * 0.17)),
    };
  };
  const draw = (t, settle) => {
    ctx.clearRect(0, 0, w, h);
    const alpha = 1 - dim;
    const home = layouts[layout] ?? layouts.scatter;
    nodes.forEach((n, i) => {
      const pull = settle ? 1 : 0.045;
      n.x += (home[i][0] + Math.sin(t * 0.001 * n.sp + n.ph) * 7 - n.x) * pull;
      n.y += (home[i][1] + Math.cos(t * 0.0012 * n.sp + n.ph) * 7 - n.y) * pull;
      const d = Math.hypot(n.x - mx, n.y - my);
      if (d < 120 && d > 0.1) {
        n.x += ((n.x - mx) / d) * 1.6;
        n.y += ((n.y - my) / d) * 1.6;
      }
    });
    const stroke = (a, x, y, colour, width) => {
      ctx.strokeStyle = colour;
      ctx.lineWidth = width;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(x, y);
      ctx.stroke();
    };
    for (let i = 0; i < N; i++)
      for (let j = i + 1; j < N; j++) {
        const [a, b] = [nodes[i], nodes[j]];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        if (d < REACH) stroke(a, b.x, b.y, `rgba(${line},${(1 - d / REACH) * 0.32 * alpha})`, 1);
      }
    for (const n of nodes) {
      const d = Math.hypot(n.x - mx, n.y - my);
      const close = d < 160;
      if (close) stroke(n, mx, my, `rgba(${near},${0.55 * (1 - d / 160) * alpha})`, 1.2);
      ctx.fillStyle = close ? `rgba(${near},${0.95 * alpha})` : `rgba(${dot},${0.8 * alpha})`;
      ctx.beginPath();
      ctx.arc(n.x, n.y, close ? 2.4 : 1.9, 0, 7);
      ctx.fill();
    }
  };
  const recolour = () => {
    [line, dot, near] = ["--net-line", "--net-dot", "--net-near"].map(token);
    if (still()) draw(0, true);
  };
  const size = () => {
    if (innerWidth === w && innerHeight <= h) return; // a phone's address bar came back: nothing to do
    const ratio = Math.min(devicePixelRatio, 2);
    [w, h] = [innerWidth, innerHeight];
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    canvas.style.height = `${h}px`;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    arrange();
    recolour();
  };
  size();
  life.on(window, "resize", size);
  life.on(window, "k-theme", recolour);
  if (still()) return;
  const cycle = ["scatter", "grid", "clusters", "ball"];
  const scroll = () => {
    const at = sections.findLastIndex((s) => (document.getElementById(s.id)?.getBoundingClientRect().top ?? 1e9) <= innerHeight / 2);
    layout = at < 0 ? "scatter" : (sections[at].layout ?? cycle[at % 4]);
    dim = Math.min(0.45, (scrollY / innerHeight) * 0.45);
  };
  scroll();
  life.on(window, "scroll", scroll, { passive: true });
  life.on(window, "resize", scroll);
  life.on(window, "pointermove", (e) => e.pointerType !== "touch" && ([mx, my] = [e.clientX, e.clientY]));
  life.on(root, "mouseleave", () => (mx = my = AWAY));
  life.loop((t) => draw(t, false));
}

// ---- cursor -----------------------------------------------------------------------------------------------------

function cursor(life) {
  if (!matchMedia("(pointer: fine)").matches || still()) return;
  const ring = make("div", { className: "k-ring", ariaHidden: "true" }, make("i"));
  const dot = make("div", { className: "k-dot", ariaHidden: "true" }, make("i"));
  document.body.append(ring, dot);
  let [x, y, rx, ry] = [-100, -100, -100, -100];
  const put = (el, px, py) => (el.style.transform = `translate(${px}px,${py}px)`);
  life.on(window, "pointermove", (e) => {
    if (e.pointerType === "touch") return;
    if (x < 0) [rx, ry] = [e.clientX, e.clientY];
    [x, y] = [e.clientX, e.clientY];
    put(dot, x, y);
    root.classList.add("k-cursor"); // hide the system pointer only once ours is in place
  });
  life.on(window, "mouseover", (e) => {
    const over = (q) => Boolean(e.target.closest?.(q));
    ring.classList.toggle("hovering", over("a,button,input,select,summary,label,.k-card,.k-chip,.k-stat,.k-hud canvas,[data-k-hover]"));
    dot.hidden = ring.hidden = over('input:not([type="range"],[type="checkbox"],[type="radio"]),textarea');
  });
  life.on(window, "pointerdown", () => ring.classList.add("pressed"));
  life.on(window, "pointerup", () => ring.classList.remove("pressed"));
  life.on(root, "mouseleave", () => {
    x = y = rx = ry = -100;
    put(dot, x, y);
  });
  life.loop(() => {
    rx += (x - rx) * 0.18;
    ry += (y - ry) * 0.18;
    put(ring, rx, ry);
  });
  life.add(() => (ring.remove(), dot.remove(), root.classList.remove("k-cursor")));
}

// ---- header, footer, minimap ------------------------------------------------------------------------------------

const SUN = "M12 7.500a4.500 4.500 0 1 0 0 9 4.500 4.500 0 0 0 0-9M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.400 1.400M17.600 17.600 19 19M5 19l1.400-1.400M17.600 6.400 19 5";
const MOON = "M20 14.500A8.500 8.500 0 0 1 9.500 4 8.500 8.500 0 1 0 20 14.500";

/** The section that holds the reading line, or undefined above the first one. */
const currentSection = (sections, line = 0.55) =>
  sections.findLast((s) => (document.getElementById(s.id)?.getBoundingClientRect().top ?? 1e9) < innerHeight * line);

function header(life, { project, sections, repo }, glide) {
  const path = make("b", {}, `~/${project}`);
  const command = make("em", { ariaHidden: "true" });
  const logo = make("a", { className: "k-logo", href: HOME },
    "mahmoud@ai:", path, "$ ", command, make("i", { className: "k-caret" }),
    make("span", { className: "k-sr" }, " back to elsayed.engineer"));
  const links = make("div", { className: "k-links", id: "k-links" },
    make("a", { className: "k-home", href: HOME }, "← portfolio"),
    ...sections.map((s) => make("a", { href: `#${s.id}` }, s.label ?? s.id)),
    ...(repo ? [make("a", { href: repo }, "github")] : []));
  const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  icon.setAttribute("viewBox", "0 0 24 24");
  icon.setAttribute("aria-hidden", "true");
  const shape = document.createElementNS("http://www.w3.org/2000/svg", "path");
  icon.append(shape);
  const flip = make("button", { className: "k-icon", type: "button" }, icon);
  const menu = make("button", { className: "k-icon k-menu", type: "button", ariaLabel: "Menu", ariaExpanded: "false" }, "≡");
  menu.setAttribute("aria-controls", "k-links");
  const nav = make("nav", { className: "k-nav", ariaLabel: "Main" }, logo, make("div", { className: "k-side" }, links, flip, menu));
  const progress = make("div", { className: "k-progress", ariaHidden: "true" });
  document.body.prepend(progress, nav);
  life.add(() => (nav.remove(), progress.remove()));

  const label = () => {
    const other = theme.get() === "light" ? "dark" : "light";
    flip.ariaLabel = flip.title = `Switch to ${other} theme`;
    shape.setAttribute("d", other === "light" ? SUN : MOON);
  };
  label();
  life.on(window, "k-theme", label);
  life.on(flip, "click", () => theme.set(theme.get() === "light" ? "dark" : "light", flip));

  const open = (yes) => {
    links.classList.toggle("open", yes);
    menu.ariaExpanded = String(yes);
    menu.textContent = yes ? "✕" : "≡";
  };
  life.on(menu, "click", () => open(!links.classList.contains("open")));
  life.on(nav, "keydown", (e) => e.key === "Escape" && links.classList.contains("open") && (open(false), menu.focus()));
  life.on(document, "click", (e) => {
    if (!nav.contains(e.target)) open(false);
  });
  life.on(links, "click", (e) => {
    const id = e.target.closest("a")?.getAttribute("href");
    open(false);
    if (!id?.startsWith("#")) return;
    e.preventDefault();
    history.replaceState(null, "", id);
    glide(document.getElementById(id.slice(1)));
  });

  // the prompt types `cd section` as you move
  let [shown, typing] = ["", 0];
  life.every(350, () => {
    const want = currentSection(sections)?.id ?? "";
    if (want === shown || typing) return;
    const text = want ? `cd ${want}` : "cd ..";
    let at = still() ? text.length - 1 : 0;
    const type = () => {
      command.textContent = text.slice(0, ++at);
      if (at < text.length) return (typing = setTimeout(type, 38));
      typing = setTimeout(() => {
        path.textContent = `~/${project}${want && `/${want}`}`;
        command.textContent = "";
        [shown, typing] = [want, 0];
      }, still() ? 0 : 300);
    };
    type();
  });
  life.add(() => clearTimeout(typing));

  const scroll = () => {
    nav.classList.toggle("scrolled", scrollY > 40);
    const max = root.scrollHeight - innerHeight;
    progress.style.scale = `${max > 0 ? Math.min(scrollY / max, 1) : 0} 1`;
    for (const s of document.querySelectorAll(".k-stage")) s.classList.toggle("lit", s.getBoundingClientRect().top + 60 < innerHeight * 0.55);
  };
  scroll();
  life.on(window, "scroll", scroll, { passive: true });
  life.on(window, "resize", scroll);
}

function footer(life, { repo, quips }, openTerminal, glide) {
  const key = make("button", { type: "button" }, "[T]", make("span", { className: "k-sr" }, " open the terminal"));
  const top = make("a", { href: "#" }, "back to top ↑");
  const foot = make("footer", { className: "k-foot" },
    make("div", {}, `© ${new Date().getFullYear()} Mahmoud El Sayed · Paris, France`),
    make("div", {}, "press ", key, ` for terminal · ${quips[Math.floor(Math.random() * quips.length)]}`,
      make("a", { href: HOME }, "elsayed.engineer"), ...(repo ? [make("a", { href: repo }, "source")] : []), top));
  document.body.append(foot);
  life.add(() => foot.remove());
  life.on(key, "click", openTerminal);
  life.on(top, "click", (e) => {
    e.preventDefault();
    glide(document.body);
  });
}

function minimap(life, sections, glide) {
  if (sections.length < 3) return;
  const H = 30 + (sections.length - 1) * 32;
  const canvas = make("canvas");
  const [name, share] = [make("b"), make("span")];
  const hud = make("div", { className: "k-hud", ariaHidden: "true" }, canvas, name, share);
  document.body.append(hud);
  life.add(() => hud.remove());
  canvas.width = 220;
  canvas.height = H * 2;
  const ctx = canvas.getContext("2d");
  const at = sections.map((_, i) => [i % 2 ? 78 : 32, 15 + i * 32]);
  let t = 0;
  const draw = (now) => {
    hud.classList.toggle("on", scrollY > innerHeight * 0.45);
    if (innerWidth < 1440 || !hud.classList.contains("on")) return;
    const active = Math.max(sections.indexOf(currentSection(sections)), 0);
    const [on, off, text] = [token("--violet"), token("--line"), token("--muted")];
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, 110, H);
    ctx.lineWidth = 1.5;
    for (let i = 0; i < at.length - 1; i++) {
      ctx.strokeStyle = i < active ? token("--violet-dim") : off;
      ctx.beginPath();
      ctx.moveTo(...at[i]);
      ctx.lineTo(...at[i + 1]);
      ctx.stroke();
    }
    if (active && !still()) {
      t = (t + 0.012) % active;
      const [a, b, k] = [at[Math.floor(t)], at[Math.floor(t) + 1], t % 1];
      ctx.fillStyle = token("--neon");
      ctx.beginPath();
      ctx.arc(a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, 2.4, 0, 7);
      ctx.fill();
    }
    at.forEach(([x, y], i) => {
      ctx.fillStyle = ctx.strokeStyle = i <= active ? on : off;
      ctx.beginPath();
      ctx.arc(x, y, i <= active ? 6 : 4.5, 0, 7);
      ctx.fill();
      if (i === active) {
        ctx.beginPath();
        ctx.arc(x, y, 10 + (still() ? 0 : Math.sin(now * 0.004) * 2), 0, 7);
        ctx.stroke();
      }
      ctx.fillStyle = text;
      ctx.font = '9px "JetBrains Mono", monospace';
      ctx.textAlign = i % 2 ? "right" : "left";
      ctx.fillText(`0${i + 1}`, x + (i % 2 ? -14 : 14), y + 3);
    });
    name.textContent = sections[active].label ?? sections[active].id;
    share.textContent = `▸ ${Math.round((100 * scrollY) / Math.max(root.scrollHeight - innerHeight, 1))}%`;
  };
  if (still()) {
    life.on(window, "scroll", () => draw(0), { passive: true });
    life.on(window, "k-theme", () => draw(0));
  } else life.loop(draw);
  life.on(canvas, "click", (e) => {
    const i = Math.round((e.offsetY - 15) / 32);
    glide(document.getElementById(sections[Math.min(Math.max(i, 0), sections.length - 1)].id));
  });
}

// ---- terminal ---------------------------------------------------------------------------------------------------

const JOKES = [
  "I told my model a joke. It overfit. Now it laughs at everything.",
  "Why did the LLM cross the road? It saw it in the training data.",
  "My code doesn't have bugs. It has undocumented agentic behavior.",
  "Temperature 0: the same joke, delivered identically, forever.",
];

function terminal(life, { project, sections, repo, commands }, glide) {
  const log = make("div", { role: "log" });
  const input = make("input", { autocomplete: "off", autocapitalize: "off", spellcheck: false, ariaLabel: "Command" });
  const form = make("form", {}, make("span", { ariaHidden: "true" }, `guest@${project}:~$`), input);
  const body = make("div", { className: "k-term-body" }, log, form);
  const close = make("button", { type: "button" }, "esc ✕");
  const box = make("div", { role: "dialog", ariaModal: "true", ariaLabel: "Terminal" },
    make("header", {}, make("span", {}, `guest@${project}: ~ · type 'help'`), close), body);
  const shade = make("div", { className: "k-term", hidden: true }, box);
  shade.setAttribute("data-lenis-prevent", "");
  document.body.append(shade);
  life.add(() => shade.remove());

  let before = null;
  const print = (text, echo) => {
    log.append(make("div", { className: echo ? "echo" : "" }, text));
    body.scrollTop = body.scrollHeight;
  };
  const show = () => {
    if (!shade.hidden) return;
    before = document.activeElement;
    shade.hidden = false;
    if (!log.childNodes.length) print(`welcome to ${project}. type 'help' to look around.`);
    input.focus();
  };
  const hide = () => {
    if (shade.hidden) return;
    shade.hidden = true;
    before?.focus?.({ preventScroll: true });
  };
  const own = {
    ls: { help: "list the sections", run: () => sections.map((s) => `${s.id}/`).join("  ") },
    cd: {
      help: "cd <section>, or cd .. for elsayed.engineer",
      run(arg) {
        const id = arg.replace(/\/$/, "");
        if (["..", "~", "/", ""].includes(id)) return (location.href = HOME), "going home…";
        const el = sections.some((s) => s.id === id) && document.getElementById(id);
        if (!el) return `no such section: ${id}`;
        hide();
        glide(el);
      },
    },
    theme: {
      help: "theme light, theme dark, or just theme",
      run(arg) {
        const next = ["light", "dark"].includes(arg) ? arg : theme.get() === "light" ? "dark" : "light";
        theme.set(next);
        return `theme: ${next}`;
      },
    },
    open: {
      help: "open github",
      run: (arg) => (arg === "github" && repo ? (window.open(repo, "_blank", "noopener"), "opening github…") : "try 'open github'."),
    },
    whoami: { run: () => "guest. for the person who built this: cd .." },
    joke: { help: "quality not guaranteed", run: () => JOKES[Math.floor(Math.random() * JOKES.length)] },
    sudo: { run: () => "permission denied: nice try though." },
    clear: { help: "clear the screen", run: () => void log.replaceChildren() },
    exit: { help: "close the terminal", run: () => void hide() },
  };
  const all = () => ({ ...own, ...(typeof commands === "function" ? commands() : commands) });
  own.help = {
    run: () => {
      const listed = Object.entries(all()).filter(([, c]) => c.help);
      const order = [...listed.filter(([n]) => !(n in own)), ...listed.filter(([n]) => n in own)];
      return `commands:\n${order.map(([n, c]) => `  ${n.padEnd(10)} ${c.help}`).join("\n")}`;
    },
  };

  life.on(form, "submit", (e) => {
    e.preventDefault();
    const raw = input.value;
    input.value = "";
    print(`guest@${project}:~$ ${raw}`, true);
    const [name, ...rest] = raw.trim().toLowerCase().split(/\s+/);
    if (!name) return;
    const list = all();
    const found = Object.hasOwn(list, name) ? list[name] : null;
    const out = found ? found.run(rest.join(" "), { close: hide }) : `command not found: ${name}. try 'help'.`;
    if (out) print(out);
  });
  life.on(close, "click", hide);
  life.on(shade, "click", (e) => {
    if (e.target === shade) hide();
    else if (body.contains(e.target) && !String(getSelection())) input.focus();
  });
  life.on(shade, "keydown", (e) => {
    if (e.key === "Escape") hide();
    if (e.key !== "Tab") return;
    e.preventDefault(); // two stops: the prompt and the close button
    (document.activeElement === close ? input : close).focus();
  });
  life.on(window, "keydown", (e) => {
    if (e.key.toLowerCase() !== "t" || e.metaKey || e.ctrlKey || e.altKey || e.defaultPrevented || !shade.hidden) return;
    if (e.target.closest?.('input:not([type="range"],[type="checkbox"],[type="radio"]),select,textarea,[contenteditable]')) return;
    e.preventDefault();
    show();
  });
  return { show, hide };
}

// ---- all together -----------------------------------------------------------------------------------------------

/**
 * Dress the page. Call once. Options:
 *   project   name in the prompt, for example "crosscheck"
 *   sections  [{ id, label?, layout? }] in page order; layout: scatter | grid | clusters | ball
 *   repo      GitHub address
 *   commands  extra terminal commands: { name: { help?, run(arg, { close }) => text } }, or a function returning them
 *   quips     lines for the footer, one is picked
 *   Lenis     the Lenis class, for eased wheel scrolling (optional)
 */
export function mount({ project, sections = [], repo = "", commands = {}, quips = ["built with caffeine & gradient descent"], Lenis } = {}) {
  const life = lifetime();
  theme.restore();
  life.on(window, "storage", (e) => e.key === THEME_KEY && theme.set(e.newValue === "light" ? "light" : "dark"));
  root.classList.add("k-ready");
  life.add(() => root.classList.remove("k-ready"));

  let lenis = null;
  if (Lenis && !still()) {
    lenis = new Lenis({ duration: 1.15, easing: (t) => Math.min(1, 1.001 - 2 ** (-10 * t)), autoRaf: true });
    life.add(() => lenis.destroy());
  }
  /** Scroll to an element: clear of the header, or centred. */
  const glide = (el, { centred = false } = {}) => {
    if (!el) return;
    const box = el.getBoundingClientRect();
    const gap = centred ? Math.max(78, (innerHeight - box.height) / 2) : 78;
    const top = el === document.body ? 0 : Math.max(scrollY + box.top - gap, 0);
    if (lenis) lenis.scrollTo(top);
    else window.scrollTo({ top, behavior: still() ? "auto" : "smooth" });
  };

  network(life, sections);
  header(life, { project, sections, repo }, glide);
  const term = terminal(life, { project, sections, repo, commands }, glide);
  footer(life, { repo, quips }, term.show, glide);
  minimap(life, sections, glide);
  cursor(life);

  // [data-k-reveal] rises into place once, including elements a framework adds later
  const seen = new IntersectionObserver((all) => {
    for (const e of all) if (e.isIntersecting) (e.target.classList.add("shown"), seen.unobserve(e.target));
  }, { threshold: 0.12 });
  const watch = () => document.querySelectorAll("[data-k-reveal]:not(.shown)").forEach((el) => seen.observe(el));
  const grown = new MutationObserver(watch);
  watch();
  grown.observe(document.body, { childList: true, subtree: true });
  life.add(() => (seen.disconnect(), grown.disconnect()));

  // Safari can get here before the stylesheet does: read the colours and positions again once it has arrived
  if (!token("--bg")) {
    const wait = setInterval(() => {
      if (!token("--bg")) return;
      clearInterval(wait);
      theme.restore();
      window.dispatchEvent(new CustomEvent("k-theme", { detail: theme.get() }));
      window.dispatchEvent(new Event("resize"));
    }, 50);
    life.add(() => clearInterval(wait));
  }

  return { glide, openTerminal: term.show, closeTerminal: term.hide, theme, destroy: life.end };
}
