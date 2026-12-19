// What every page needs: a view, a session, a source (live relay or the recorded demo), time travel.
//   ?live=1          watch the relay this page is served from
//   ?rec=<url>       replay a recording (default: the demo build, looping)
//   ?step=N          jump to step N and hold there (the next thought shows): for stills
//   ?speed=2         replay speed
//   ?theme=light|dark
import { connectLive, LiveView, Session, measure, replay, params, pickTheme, type Frame, type Step, type Theme } from "./live";

export type AppHooks = {
  onTask?(text: string): void;
  onThought?(text: string, step: number): void;
  onStep?(step: Step, atHead: boolean): void;
  onShow?(index: number, step: Step): void; // the view now shows this step (live or scrubbed)
  onDone?(): void;
  onReset?(): void;
  onUser?(text: string): void;
  onLive?(state: "live" | "replay" | "offline"): void;
};

export function startApp(canvas: HTMLCanvasElement, hooks: AppHooks, opts: { theme?: Theme; edgeColor?: number } = {}) {
  const theme = pickTheme(opts.theme ?? "dark");
  document.documentElement.dataset.theme = theme;
  const view = new LiveView(canvas, { theme, edgeColor: opts.edgeColor });
  const sess = new Session();
  let shown = -1; // index into sess.steps the view shows
  let follow = true;
  const holdAt = params.get("step") ? Number(params.get("step")) : null;
  let frozen = false;

  const show = (i: number, animate: boolean) => {
    const st = sess.steps[i];
    if (!st) return;
    view.show(sess, st.call.h.scene!, animate);
    shown = i;
    hooks.onShow?.(i, st);
  };

  sess.on((ev) => {
    if (ev.type === "reset") {
      shown = -1;
      follow = true;
      view.show(sess, { objects: [], materials: {}, lights: [], camera: { pos: [], target: [], lens: null, sensor: null }, aabb: [{ x: -0.2, y: -0.2, z: 0 }, { x: 0.2, y: 0.2, z: 0.2 }] }, false);
      view.userMoved = false;
      hooks.onReset?.();
    } else if (ev.type === "task") hooks.onTask?.(ev.text);
    else if (ev.type === "thought") hooks.onThought?.(ev.text, sess.steps.length + 1);
    else if (ev.type === "user") hooks.onUser?.(ev.text);
    else if (ev.type === "done") hooks.onDone?.();
    else if (ev.type === "step") {
      const atHead = follow;
      hooks.onStep?.(ev.step, atHead);
      if (follow) {
        show(ev.step.index - 1, !fastForward);
        measure(view, ev.step.call, ev.step.call.blobs.byteLength);
      }
    }
  });

  let fastForward = false;
  let send: (m: unknown) => void = () => {};
  const push = (f: Frame) => {
    if (frozen) return;
    sess.push(f);
    if (holdAt !== null && f.h.kind === "note" && f.h.type === "thought" && sess.steps.length >= holdAt) frozen = true;
    if (holdAt !== null && f.h.kind === "note" && f.h.type === "done") frozen = true;
    if (frozen) {
      fastForward = false;
      // Stills of the moment a part grows in: replay the held step's arrival, slowly.
      if (params.get("grow") && sess.steps.length > 1) {
        const i = sess.steps.length - 1;
        view.revealSlow = 1;
        view.revealHold = Number(params.get("grow")) || 0.6;
        show(i - 1, false);
        setTimeout(() => show(i, true), 80);
      }
    }
  };

  if (params.get("live")) {
    const c = connectLive(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`, push, (s) => hooks.onLive?.(s === "open" ? "live" : "offline"));
    send = c.send;
  } else {
    hooks.onLive?.("replay");
    const rec = params.get("rec") ?? new URL("../../recordings/turntable.nbl", import.meta.url).href;
    const run = async () => {
      fastForward = holdAt !== null;
      const r = await replay(rec, (f) => {
        push(f);
      }, { speed: holdAt !== null ? 1e6 : Number(params.get("speed") ?? 1) });
      return r;
    };
    run();
    if (holdAt === null) {
      // Loop the demo: start again a while after it finishes.
      sess.on((ev) => {
        if (ev.type === "done") setTimeout(() => run(), 9000);
      });
    }
  }

  const api = {
    view,
    sess,
    theme,
    get shown() {
      return shown;
    },
    get following() {
      return follow;
    },
    /** Time travel: show step i; stop following live until `live()`. */
    goTo(i: number) {
      if (i < 0 || i >= sess.steps.length) return;
      follow = i === sess.steps.length - 1;
      show(i, false);
    },
    live() {
      follow = true;
      show(sess.steps.length - 1, false);
    },
    setTheme(t: Theme) {
      document.documentElement.dataset.theme = t;
      view.setTheme(t);
    },
    send(code: string) {
      send({ op: "eval", code });
    },
  };
  (globalThis as any).__app = api;
  return api;
}

/** Reveal text word by word (thoughts read as if streamed). */
export function typeInto(el: HTMLElement, text: string, msPerWord = 55) {
  el.textContent = "";
  const words = text.split(/(\s+)/);
  const spans: HTMLSpanElement[] = [];
  for (const w of words) {
    const s = document.createElement("span");
    s.textContent = w;
    s.className = "w";
    el.appendChild(s);
    spans.push(s);
  }
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches || params.get("step");
  spans.forEach((s, i) => {
    if (reduce) s.classList.add("in");
    else setTimeout(() => s.classList.add("in"), i * (msPerWord / 2));
  });
}

/** `cyl(0.15, 0.022, segs=96) | on(deck)` → HTML with quiet syntax colouring. */
export function highlightDsl(src: string): string {
  const esc = src.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  return esc
    .replace(/"([^"]*)"/g, '<span class="s">"$1"</span>')
    .replace(/(#[0-9a-fA-F]{6})/g, '<i class="hx" style="--sw:$1"></i><span class="n">$1</span>')
    .replace(/\b([a-z_]+)(?=\()/g, '<span class="f">$1</span>')
    .replace(/(?<![\w#">-])(-?\d+(?:\.\d+)?)/g, '<span class="n">$1</span>')
    .replace(/\|/g, '<span class="p">|</span>');
}
