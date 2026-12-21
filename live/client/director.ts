// Wires a session to a Theatre: sources (live relay or the recorded demo), what the agent is looking at,
// checks made visible, time travel, stills. Pages add their own language on top through hooks.
//   ?live=1  ?rec=<url>  ?step=N (hold there)  ?hold=0.55 (freeze performances mid-way)  ?speed=1  ?theme=light|dark
//   ?lapse=1 (time-lapse a long real session)  ?room=<id>
import { connectLive, replay, Session, params, type Frame, type Step, type Header } from "./live";
import { Theatre, type Look } from "./theatre";
import { connectRoom } from "./room";

export type Hooks = {
  onTask?(text: string): void;
  onThought?(text: string, next: number, agent?: string): void;
  onStep?(step: Step): void;
  beforeShow?(step: Step, animate: boolean): void;
  onShow?(i: number, step: Step, live: boolean): void;
  onCheck?(kind: "fail" | "pass", a: string, b: string, text: string): void;
  onDone?(): void;
  /** Something viewers should know: the room's history is full, or a mesh was too large to stream. */
  onNotice?(kind: "truncated" | "omitted", n: number): void;
  onReset?(): void;
  onLive?(state: "live" | "replay" | "offline"): void;
  /** Replay pacing: `ratio` = real time / shown time for the wait before the next frame (time-lapse cue). */
  onPace?(ratio: number, ms: number): void;
};

/** What a step works on: the parts it made or changed; nothing (= the whole) for light, camera, renders. */
export function focusOf(step: Step): string[] {
  const h = step.call.h;
  // MCP names it nb_eval; the HTTP worker (and so the recordings of agents sharing one) names it eval.
  if ((h.tool !== "nb_eval" && h.tool !== "eval") || h.args?.preview) return [];
  return [...step.added, ...step.changed];
}

export function checksOf(h: Header) {
  const t = h.text ?? "";
  const fails = [...t.matchAll(/EXPECT FAIL\[(\w+)~(\w+)\][^:]*:\s*(.*)$/gm)].map((m) => ({ a: m[1], b: m[2], text: m[3] }));
  const passed = /EXPECT: all \d+ passed/.test(t);
  const inter = [...t.matchAll(/INTERSECT\[(\w+) <-> (\w+)\]: depth=([\d.]+)/g)].map((m) => ({ a: m[1], b: m[2], text: `${(Number(m[3]) * 1000).toFixed(1)} mm` }));
  return { fails: [...fails, ...inter], passed };
}

export function direct(canvas: HTMLCanvasElement, looks: { light: Look; dark: Look }, hooks: Hooks, def: "light" | "dark" = "dark", opts: { rec?: string } = {}) {
  const t = params.get("theme");
  let theme: "light" | "dark" = t === "light" || t === "dark" ? t : def;
  document.documentElement.dataset.theme = theme;
  const view = new Theatre(canvas, looks[theme]);
  const sess = new Session();
  (window as any).__nb = { view, sess, get recent() { return recent; } }; // for probes and measurements (tools/)
  let shown = -1;
  let follow = true;
  let fast = false;
  let frozen = false;
  let open: { a: string; b: string }[] = [];
  let recent: { id: string; t: number }[] = [];
  const holdAt = params.get("step") ? Number(params.get("step")) : null;

  const show = (i: number, animate: boolean) => {
    const st = sess.steps[i];
    if (!st) return;
    if (!animate && i < shown) view.clear(); // scrubbing back: rebuild quietly
    hooks.beforeShow?.(st, animate);
    // With several agents at work, the camera holds everything touched in the last few seconds.
    const now = performance.now();
    recent = recent.filter((r) => now - r.t < 1200 && animate);
    for (const id of focusOf(st)) recent.push({ id, t: now });
    const ids = [...new Set(recent.map((r) => r.id))];
    view.show(sess, st.call.h.scene!, animate, ids.length ? ids : focusOf(st));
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
    else if (ev.type === "thought") hooks.onThought?.(ev.text, sess.steps.length + 1, ev.agent);
    else if (ev.type === "done") hooks.onDone?.();
    else if (ev.type === "truncated") hooks.onNotice?.("truncated", ev.kept);
    else if (ev.type === "omitted") hooks.onNotice?.("omitted", ev.tris);
    else if (ev.type === "step") {
      hooks.onStep?.(ev.step);
      if (follow) {
        show(ev.step.index - 1, !fast);
        const f = ev.step.call;
        if (f.h.t_call) view.afterPaint((tp) => ((globalThis as any).__nbLat ??= []).push({ seq: f.h.seq, total: tp - f.h.t_call!, toBrowser: f.tRecv - f.tRelay }));
      }
    }
  });

  let thoughts = false; // sessions without a thought channel (MCP, CLI) hold on the call itself
  const push = (f: Frame) => {
    if (frozen) return;
    sess.push(f);
    if (f.h.type === "thought") thoughts = true;
    const atStep = f.h.kind === "note" ? (f.h.type === "thought" ? sess.steps.length >= holdAt! : f.h.type === "done") : f.h.kind === "call" && !thoughts && sess.steps.length >= holdAt!;
    if (holdAt !== null && atStep) {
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
  // A hosted room (one per agent session): /r/<id> on neoblender.flowith.io, or ?room=<id>[&roomHost=host:port].
  const roomId = params.get("room") ?? /^\/r\/([A-Za-z0-9]{12,40})\/?$/.exec(location.pathname)?.[1];
  if (roomId) {
    const c = connectRoom(roomId, params.get("roomHost") ?? location.host, push, (s) => hooks.onLive?.(s === "open" ? "live" : "offline"));
    send = c.send;
  } else if (params.get("live")) {
    const c = connectLive(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`, push, (s) => hooks.onLive?.(s === "open" ? "live" : "offline"));
    send = c.send;
  } else {
    hooks.onLive?.("replay");
    const rec = params.get("rec") ?? new URL(opts.rec ?? "../../recordings/duo.nbl", location.href).href;
    // ?from=N: arrive at step N quietly, then play on in real time (clips of the ending).
    const from = params.get("from") ? Number(params.get("from")) : null;
    const run = () => {
      fast = holdAt !== null || from !== null;
      return replay(rec, (f) => {
        push(f);
        if (from !== null && fast && sess.steps.length >= from - 1) fast = false;
      }, {
        speed: holdAt !== null ? 1e6 : Number(params.get("speed") ?? 1),
        maxGap: 2400,
        lapse: !!params.get("lapse") && holdAt === null,
        onDelay: (gap, ms) => !fast && !!params.get("lapse") && hooks.onPace?.(gap / Math.max(ms, 1), ms),
        skip: () => from !== null && sess.steps.length < from - 1,
      });
    };
    run();
    // A recording starts over a little after it ends, unless the viewer is looking back through it (then once
    // they return to the newest step).
    const again = () => (follow ? run() : setTimeout(again, 3000));
    if (holdAt === null && !params.get("once")) sess.on((ev) => ev.type === "done" && setTimeout(again, 9000));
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
    /** The next step, performed as it was the first time (playback); following again once it is the latest. */
    advance() {
      const i = shown + 1;
      if (i >= sess.steps.length) return;
      follow = i === sess.steps.length - 1;
      show(i, true);
    },
    /** Back to before the first step (a replay from the start begins here). */
    rewind() {
      follow = false;
      shown = -1;
      open = [];
      view.clear();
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

const isRender = (h: Header) => h.tool === "nb_render" || h.tool === "render";
const isObserve = (h: Header) => h.tool === "nb_observe" || h.tool === "observe";
/** A finished picture (path trace, Cycles, EEVEE), not one of the engine's viewport glances. */
export const isPhoto = (h: Header) => isRender(h) && ["pathtrace", "cycles", "eevee"].includes(h.args?.mode ?? "pathtrace");
const OBSERVE: Record<string, string> = { measure: "Measure", part: "Inspect", lint: "Lint", check: "Export check", expect: "Checks", compare: "Compare" };

/** One readable line for a call: `case = cyl(0.02, 0.0085, …)`. Long point lists collapse to `[…]`. */
export function opLine(h: Header, max = 140): string {
  const a = h.args ?? {};
  if (isRender(h)) {
    const size = a.width && a.height ? `${a.width}×${a.height}` : "";
    return `${h.tool}(${[a.mode ?? "pathtrace", size, a.samples ? `${a.samples} spp` : ""].filter(Boolean).join(", ")})`;
  }
  if (isObserve(h)) return `${h.tool}(${[a.mode ?? "delta", a.part, a.a, a.b].filter(Boolean).join(", ")})`;
  if (a.preview) return `nb_eval(preview="${a.preview}")`;
  const code: string = (a.code ?? "").replace(/^units\("m"\)\n/, "");
  const first = code.split("\n").find((l) => l.trim() && !l.startsWith("_")) ?? code.split("\n")[0] ?? "";
  const short = first.replace(/\[\([^\]]{40,}\]/g, "[…]");
  return short.length > max ? short.slice(0, max - 1) + "…" : short;
}

/** The parts a look names (a measurement's two parts, an inspected part): where the agent's cursor goes. */
export function lookedAt(h: Header): string[] {
  if (!isObserve(h)) return [];
  const a = h.args ?? {};
  return [a.part, a.a, a.b].filter((x): x is string => typeof x === "string" && !!x);
}

/** Where a measurement was taken, in the engine's coordinates: the contact point, the middle of the two
 *  closest points, a ray's hit, or the top of one part's bounds (all printed in the answer). The agent's
 *  cursor points there. */
export function lookPoint(h: Header): [number, number, number] | null {
  if (!isObserve(h) || h.args?.mode !== "measure") return null;
  const t = h.text ?? "";
  const P = String.raw`\((-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\)`;
  const pair = new RegExp(String.raw`closest ${P} on \S+ / ${P} on`).exec(t);
  if (pair) {
    const v = pair.slice(1).map(Number);
    return [(v[0] + v[3]) / 2, (v[1] + v[4]) / 2, (v[2] + v[5]) / 2];
  }
  const one = new RegExp(String.raw`(?:\bat|\bpoint) ${P}`).exec(t);
  if (one) return [Number(one[1]), Number(one[2]), Number(one[3])];
  // One part's bounds: the middle of its top (engine Z is up).
  const b = new RegExp(String.raw`BOUNDS\[[^\]]*\]: min ${P} max ${P}`).exec(t);
  if (b) {
    const v = b.slice(1).map(Number);
    return [(v[0] + v[3]) / 2, (v[1] + v[4]) / 2, v[5]];
  }
  return null;
}

/** What a call does, in a few words, for the caption when the agent's own words are not streamed. */
export function sayOf(h: Header): string {
  if (isObserve(h)) {
    const [x, y] = lookedAt(h);
    const what = OBSERVE[h.args?.mode ?? ""] ?? "Look over the scene";
    if (h.args?.mode === "measure") return x && y ? `Measure ${x} ↔ ${y}` : x ? `Measure ${x}` : "Cast a ray";
    return x ? `${what} ${x}` : what;
  }
  if (isRender(h)) return isPhoto(h) ? "Render" : "Check the framing";
  return titleOf(h);
}

export function titleOf(h: Header): string {
  if (isRender(h)) return isPhoto(h) ? "Render" : "Review";
  if (isObserve(h)) return OBSERVE[h.args?.mode ?? ""] ?? "Look";
  if (h.args?.preview) return "Review";
  const code: string = h.args?.code ?? "";
  const names = [...code.matchAll(/^\s*([A-Za-z]\w*)\s*=/gm)].map((m) => m[1]);
  if (names.length) return [...new Set(names)].slice(0, 3).join(" · ");
  const fn = code.match(/^\s*([a-z_]+)\(/m);
  return fn ? (fn[1] === "env" ? "Light" : fn[1]) : (h.tool ?? "call").replace(/^nb_/, "");
}
