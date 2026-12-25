// Time-lapse pacing for replays of real agent sessions (?lapse=1). Waiting fast-forwards: an agent thinking, a
// path trace computing, a render that shows nothing new. What changes the scene keeps its beat, and an agent's
// reaction to its own render stays up long enough to read. Returns, per frame, the delay before it (ms).
import type { Header } from "./live";

const MS = {
  task: 2000, // the brief
  thoughtBeforeCall: 200, // the caption stays up through the call it announces
  thought: 220, // chatter between calls ("I'll check what's ready") flashes by
  reactionPerChar: 22, // what the agent says after looking at its own render: time to read it
  reactionMin: 900,
  reactionMax: 2200,
  eval: 360, // parts overlap as they develop: fast, not frantic
  render: 1800, // a render that shows something new
  renderRepeat: 600, // same visible scene as the last render (lights or camera tweaks)
  other: 200,
};

export function lapseDelays(hs: Header[], ts: number[]): number[] {
  const n = hs.length;
  const sig = (h: Header) =>
    (h.scene?.objects ?? [])
      .filter((o: any) => o.vis !== false)
      .map((o: any) => `${o.id}:${o.mesh}`)
      .sort()
      .join("|");
  // Renders that look like the previous one (same visible parts and shapes).
  const repeat = new Array<boolean>(n).fill(false);
  let lastSig: string | null = null;
  for (let i = 0; i < n; i++) {
    const h = hs[i];
    if (h.kind !== "call" || !isRender(h)) continue;
    const s = sig(h);
    repeat[i] = s === lastSig;
    lastSig = s;
  }
  const dwell = (k: number) => {
    const h = hs[k];
    if (h.kind === "note" && h.type === "task") return MS.task;
    if (h.kind === "note" && h.type === "thought") {
      // Right after the same agent's render: its reaction.
      for (let j = k - 1; j >= 0; j--) {
        const p = hs[j];
        if (p.kind !== "call") continue;
        if ((p.agent ?? "") !== (h.agent ?? "")) continue;
        if (isRender(p)) return Math.min(MS.reactionMax, Math.max(MS.reactionMin, (h.text ?? "").length * MS.reactionPerChar));
        break;
      }
      const nx = hs[k + 1];
      if (nx && nx.kind === "call" && (nx.agent ?? "") === (h.agent ?? "")) return MS.thoughtBeforeCall;
      return MS.thought;
    }
    if (h.kind === "call") return isPhoto(h) ? (repeat[k] ? MS.renderRepeat : MS.render) : MS.eval; // a viewport preview is only a glance
    return MS.other;
  };
  const out = [0];
  for (let i = 1; i < n; i++) out.push(Math.max(0, Math.min(ts[i] - ts[i - 1], dwell(i - 1))));
  return out;
}

export const isRender = (h: Header) => h.tool === "render" || h.tool === "nb_render";
export const isPhoto = (h: Header) => isRender(h) && ["pathtrace", "relight", "cycles", "eevee"].includes(h.args?.mode ?? "pathtrace");
