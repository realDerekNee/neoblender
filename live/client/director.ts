// Wires a session to a Theatre: sources (live relay or the recorded demo), what the agent is looking at,
// checks made visible, time travel, stills. Pages add their own language on top through hooks.
//   ?live=1  ?rec=<url>  ?step=N (hold there)  ?hold=0.55 (freeze performances mid-way)  ?speed=1  ?theme=light|dark
import { connectLive, replay, Session, params, type Frame, type Step, type Header } from "./live";
import { Theatre, type Look } from "./theatre";

export type Hooks = {
  onTask?(text: string): void;
  onThought?(text: string, next: number): void;
  onStep?(step: Step): void;
  onShow?(i: number, step: Step, live: boolean): void;
  onCheck?(kind: "fail" | "pass", a: string, b: string, text: string): void;
  onDone?(): void;
  onReset?(): void;
  onLive?(state: "live" | "replay" | "offline"): void;
};

/** What a step works on: the parts it made or changed; nothing (= the whole) for light, camera, renders. */
export function focusOf(step: Step): string[] {
  const h = step.call.h;
  if (h.tool !== "nb_eval" || h.args?.preview) return [];
  return [...step.added, ...step.changed];
}

export function checksOf(h: Header) {
  const t = h.text ?? "";
  const fails = [...t.matchAll(/EXPECT FAIL\[(\w+)~(\w+)\][^:]*:\s*(.*)$/gm)].map((m) => ({ a: m[1], b: m[2], text: m[3] }));
  const passed = /EXPECT: all \d+ passed/.test(t);
  const inter = [...t.matchAll(/INTERSECT\[(\w+) <-> (\w+)\]: depth=([\d.]+)/g)].map((m) => ({ a: m[1], b: m[2], text: `${(Number(m[3]) * 1000).toFixed(1)} mm` }));
  return { fails: [...fails, ...inter], passed };
}

export function direct(canvas: HTMLCanvasElement, looks: { light: Look; dark: Look }, hooks: Hooks, def: "light" | "dark" = "dark") {
  const t = params.get("theme");
  let theme: "light" | "dark" = t === "light" || t === "dark" ? t : def;
  document.documentElement.dataset.theme = theme;
  const view = new Theatre(canvas, looks[theme]);
  const sess = new Session();
  let shown = -1;
  let follow = true;
  let fast = false;
  let frozen = false;
  let open: { a: string; b: string }[] = [];
  const holdAt = params.get("step") ? Number(params.get("step")) : null;

  const show = (i: number, animate: boolean) => {
    const st = sess.steps[i];
    if (!st) return;
    if (!animate && i < shown) view.clear(); // scrubbing back: rebuild quietly
    view.show(sess, st.call.h.scene!, animate, focusOf(st));
    // Checks: a new failure lights up; a pass after a failure is the fix.
    const c = checksOf(st.call.h);
    for (const f of c.fails) {
      view.flagFail(f.a, f.b, f.text);
      if (!open.some((o) => o.a === f.a && o.b === f.b)) open.push({ a: f.a, b: f.b });
      hooks.onCheck?.("fail", f.a, f.b, f.text);
    }
    if (!c.fails.length && open.length) {
      for (const o of open) {
        view.flagFixed(o.a, o.b);
        hooks.onCheck?.("pass", o.a, o.b, view.flags.find((f) => f.a === o.a && f.b === o.b)?.text ?? "clear");
      }
      open = [];
    }
    if (st.call.h.tool === "nb_render" && view.look.develop.land === "final") view.landAll();
    shown = i;
    hooks.onShow?.(i, st, follow);
  };

  sess.on((ev) => {
    if (ev.type === "reset") {
      shown = -1;
      follow = true;
      open = [];
      view.clear();
      hooks.onReset?.();
    } else if (ev.type === "task") hooks.onTask?.(ev.text);
    else if (ev.type === "thought") hooks.onThought?.(ev.text, sess.steps.length + 1);
    else if (ev.type === "done") hooks.onDone?.();
    else if (ev.type === "step") {
      hooks.onStep?.(ev.step);
      if (follow) {
        show(ev.step.index - 1, !fast);
        const f = ev.step.call;
        if (f.h.t_call) view.afterPaint((tp) => ((globalThis as any).__nbLat ??= []).push({ seq: f.h.seq, total: tp - f.h.t_call!, toBrowser: f.tRecv - f.tRelay }));
      }
    }
  });

  const push = (f: Frame) => {
    if (frozen) return;
    sess.push(f);
    if (holdAt !== null && f.h.kind === "note" && (f.h.type === "thought" ? sess.steps.length >= holdAt : f.h.type === "done")) {
      frozen = true;
      fast = false;
      const hold = params.get("hold");
      if (hold && sess.steps.length) {
        // Stills mid-performance: replay the held step's arrival and freeze it at that fraction.
        const i = sess.steps.length - 1;
        view.hold = Number(hold);
        view.clear();
        if (i > 0) show(i - 1, false);
        show(i, true);
      }
    }
  };

  let send: (m: unknown) => void = () => {};
  if (params.get("live")) {
    const c = connectLive(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`, push, (s) => hooks.onLive?.(s === "open" ? "live" : "offline"));
    send = c.send;
  } else {
    hooks.onLive?.("replay");
    const rec = params.get("rec") ?? new URL("../../recordings/watch.nbl", import.meta.url).href;
    const run = () => {
      fast = holdAt !== null;
      return replay(rec, push, { speed: holdAt !== null ? 1e6 : Number(params.get("speed") ?? 1), maxGap: 2400 });
    };
    run();
    if (holdAt === null && !params.get("once")) sess.on((ev) => ev.type === "done" && setTimeout(run, 9000));
  }

  const api = {
    view,
    sess,
    get theme() {
      return theme;
    },
    get shown() {
      return shown;
    },
    get following() {
      return follow;
    },
    goTo(i: number) {
      if (i < 0 || i >= sess.steps.length) return;
      follow = i === sess.steps.length - 1;
      show(i, false);
    },
    live() {
      follow = true;
      show(sess.steps.length - 1, false);
    },
    setTheme(next: "light" | "dark") {
      theme = next;
      document.documentElement.dataset.theme = next;
      view.setLook(looks[next]);
    },
    send(code: string) {
      send({ op: "eval", code });
    },
  };
  (globalThis as any).__app = api;
  return api;
}

/** Words that arrive as if streamed. */
export function typeInto(el: HTMLElement, text: string, msPerWord = 60) {
  el.textContent = "";
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches || params.has("step");
  text.split(/(\s+)/).forEach((w, i) => {
    const s = document.createElement("span");
    s.textContent = w;
    s.className = "w";
    el.appendChild(s);
    if (reduce) s.classList.add("in");
    else setTimeout(() => s.classList.add("in"), i * (msPerWord / 2));
  });
}

export function esc(s: string) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
}

/** Quiet DSL colouring: functions, numbers, strings, pipes. */
export function dsl(src: string): string {
  return esc(src)
    .replace(/"([^"]*)"/g, '<span class="s">"$1"</span>')
    .replace(/(#[0-9a-fA-F]{6})/g, '<i class="hx" style="--sw:$1"></i><span class="n">$1</span>')
    .replace(/\b([a-z_]+)(?=\()/g, '<span class="f">$1</span>')
    .replace(/(?<![\w#">-])(-?\d+(?:\.\d+)?)/g, '<span class="n">$1</span>')
    .replace(/\|/g, '<span class="p">|</span>');
}

/** One readable line for a call: `case = cyl(0.02, 0.0085, …)`. Long point lists collapse to `[…]`. */
export function opLine(h: Header, max = 140): string {
  if (h.tool === "nb_render") return `nb_render(pathtrace, ${h.args?.width}×${h.args?.height}, ${h.args?.samples} spp)`;
  if (h.args?.preview) return `nb_eval(preview="${h.args.preview}")`;
  const code: string = (h.args?.code ?? "").replace(/^units\("m"\)\n/, "");
  const first = code.split("\n").find((l) => l.trim() && !l.startsWith("_")) ?? code.split("\n")[0] ?? "";
  const short = first.replace(/\[\([^\]]{40,}\]/g, "[…]");
  return short.length > max ? short.slice(0, max - 1) + "…" : short;
}

export function titleOf(h: Header): string {
  if (h.tool === "nb_render") return "Render";
  if (h.args?.preview) return "Review";
  const code: string = h.args?.code ?? "";
  const names = [...code.matchAll(/^\s*([A-Za-z]\w*)\s*=/gm)].map((m) => m[1]);
  if (names.length) return [...new Set(names)].slice(0, 3).join(" · ");
  const fn = code.match(/^\s*([a-z_]+)\(/m);
  return fn ? (fn[1] === "env" ? "Light" : fn[1]) : "call";
}
