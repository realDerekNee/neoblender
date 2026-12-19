// Two agents build one watch on one NeoBlender session (HTTP worker): Claude Code takes the case, dial, crystal,
// light and render; Codex takes the crown, straps, indices and hands. Bursts (stitching, twelve indices) are
// many quick calls in a row. The clearance check is a hand-off: Claude's crystal fails Codex's chrono hand, Codex fixes it.
import { STEPS as S, TASK, PARTS } from "./watch";
export { TASK };

export type Op = { agent: "claude-code" | "codex"; at: number; thought?: string; path?: "/eval" | "/render"; body: Record<string, unknown> };
const code = (i: number, line?: number) => {
  const c = (S[i].args as any).code as string;
  return line === undefined ? c : c.split("\n")[line];
};
const CC = "claude-code" as const, CX = "codex" as const;
const ops: Op[] = [
  { agent: CC, at: 0.9, thought: "Plinth first: polished black stone.", body: { code: code(0), reset: true } },
  { agent: CC, at: 2.4, thought: "Case, 42 mm, lugs curving to the wrist.", body: { code: code(1) } },
  { agent: CX, at: 3.2, thought: "I'll take the crown and pushers.", body: { code: [code(9, 0), code(9, 1)].join("\n") } },
  { agent: CC, at: 4.4, thought: "42 reads big. Down to 40.", body: { code: code(2) } },
  { agent: CX, at: 5.0, body: { code: code(9, 2) } },
  { agent: CC, at: 6.2, thought: "Bezel with a coin edge.", body: { code: code(3) } },
  { agent: CX, at: 7.0, thought: "Straps, tapering onto the stone.", body: { code: code(12, 0) } },
  { agent: CX, at: 7.5, body: { code: code(12, 1) } },
];
// Stitching: a burst of short calls, one run of stitches each.
const st = [...PARTS.stitchAt(1), ...PARTS.stitchAt(-1)];
const runs = 6;
for (let r = 0; r < runs; r++) {
  const at = st.filter((_, i) => i % runs === r);
  ops.push({ agent: CX, at: 8.1 + r * 0.11, thought: r === 0 ? "Stitching." : undefined, body: { code: `${r === 0 ? "_stitch = box(0.00034, 0.001, 0.00016)\n" : ""}stitch_${r} = inst(_stitch, at=${PARTS.P(at)}, mat="matte_white", prefix="st${r}")` } });
}
ops.push(
  { agent: CC, at: 8.4, thought: "Dial, forest green; three sub-dials.", body: { code: code(4) } },
  { agent: CC, at: 9.9, body: { code: code(5) } },
);
// Twelve indices, one call each.
PARTS.idx.forEach((p, k) =>
  ops.push({
    agent: CX,
    at: 10.8 + k * 0.09,
    thought: k === 0 ? "Twelve gold indices." : undefined,
    body: { code: `i${String(k).padStart(2, "0")} = box(0.0008, 0.0029, 0.0005) | bevel(0.00012) | rot(0, 0, ${-p.a}) | move(${p.x.toFixed(5)}, ${p.y.toFixed(5)}, ${(PARTS.dialTop + 0.00025).toFixed(5)}) | material("gold")` },
  }),
);
ops.push(
  { agent: CX, at: 12.6, thought: "Hands at ten past ten.", body: { code: code(7) } },
  { agent: CX, at: 13.3, body: { code: code(8) } },
  { agent: CC, at: 14.6, thought: "Sapphire crystal. Checking the chrono clears it.", body: { code: code(10) } },
  { agent: CX, at: 16.4, thought: "My chrono sits in the crystal. Dropping it half a millimetre.", body: { code: code(11) } },
  { agent: CC, at: 18.0, thought: "Catalogue light: black studio, soft key, rim.", body: { code: code(13) } },
  { agent: CC, at: 19.6, thought: "Path-trace the hero shot.", path: "/render", body: { mode: "pathtrace", width: 1920, height: 1080, samples: 256 } },
);
export const OPS = ops.sort((a, b) => a.at - b.at);
