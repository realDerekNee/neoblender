// The demo build: a chronograph on a stone plinth, in the steps an agent would take (incremental nb_eval).
// Units are metres. Dial plane faces +Z. Story beats: a size change (42 → 40 mm), a lint catch (the chrono
// hand cuts into the crystal) and its fix.
import { lug as lugRings, caseProfile } from "./watch-lugs";
// Case centre height once it stands on the plinth (plinth top 0.014 + half the 8.5 mm case).
const CASE_Z = 0.01825;
const lugsCode = (r: number, cx: number) => {
  const shift = (rings: string) => rings.replace(/\(([-\d.e]+),([-\d.e]+),([-\d.e]+)\)/g, (_m, x, y, z) => `(${x},${y},${(+z + CASE_Z).toFixed(5)})`);
  let k = 0;
  const out: string[] = [];
  for (const sx of [1, -1]) for (const sy of [1, -1]) out.push(`lug_${k++} = loft(rings=${shift(lugRings(r, sx * cx, sy))}) | material("brushed_steel")`);
  return out.join("\n");
};
export const TASK = "A 40 mm chronograph: steel, gold, sapphire and tan leather, on a stone plinth.";
export type Step = { thought: string; tool: string; args: Record<string, unknown>; think?: number; after?: number };

const f = (v: number) => +v.toFixed(5);
const P = (pts: number[][]) => "[" + pts.map((p) => "(" + p.map(f).join(",") + ")").join(",") + "]";
const deg = Math.PI / 180;

// Plinth top 0.014; case 0.014–0.0225; dial top 0.0231; crystal 0.0236–0.0248.
const Z = { plinth: 0.014, dialTop: 0.0231, hour: 0.0233, minute: 0.0235, chrono: 0.02425, crystal: 0.024 };

// 12 applied indices at r = 13.6 mm, pointing at the centre.
const idx = Array.from({ length: 12 }, (_, i) => i * 30);
const idxAt = P(idx.map((a) => [Math.sin(a * deg) * 0.0136, Math.cos(a * deg) * 0.0136, Z.dialTop]));
const idxRot = P(idx.map((a) => [0, 0, -a]));

// Hands at 10:09, the catalogue time.
const leaf = (len: number, w: number, tail: number) =>
  P([[0, -tail], [w * 0.5, 0], [w * 0.42, len * 0.72], [0, len], [-w * 0.42, len * 0.72], [-w * 0.5, 0]]);
const sub = [[0, -0.0072], [-0.0072, 0], [0.0072, 0]]; // 6, 9, 3 o'clock

// Lugs: a side profile (y, z in case space, case centre at z = 0, top at 0.00425) extruded 4.2 mm wide.
// The top flows out of the case and turns down to the tip, like a real case's horns.
const lugProfile: number[][] = (() => {
  const top: number[][] = [];
  for (let i = 0; i <= 10; i++) {
    const t = i / 10;
    const y = 0.0135 + t * 0.0122;
    const z = 0.0031 - 0.0049 * Math.pow(t, 2.2); // falls away toward the tip
    top.push([y, z]);
  }
  const tip: number[][] = [];
  for (let i = 1; i <= 5; i++) {
    const a = (i / 6) * Math.PI;
    tip.push([0.0257 + Math.sin(a) * 0.0006, -0.0018 - (1 - Math.cos(a)) * 0.0009]);
  }
  const under: number[][] = [];
  for (let i = 10; i >= 0; i--) {
    const t = i / 10;
    under.push([0.0135 + t * 0.012, -0.0040 + 0.0004 * Math.pow(t, 1.5)]);
  }
  return [...top, ...tip, ...under];
})();

// Strap: rounded cross-sections along y; thicker and wider at the lugs, tapering, curving down onto the stone.
// zc(y) is the strap's mid-surface (world), t(y) thickness, w(y) width. Mirrored for the bottom strap.
const Z0 = 0.014; // plinth top
const strapY0 = 0.0218, strapY1 = 0.082;
const zc = (y: number) => {
  const k = Math.min(1, Math.max(0, (y - strapY0) / 0.016));
  const e = k * k * (3 - 2 * k);
  return 0.0167 * (1 - e) + (Z0 + th(y) / 2) * e;
};
const th = (y: number) => 0.0036 - 0.0009 * Math.min(1, (y - strapY0) / (strapY1 - strapY0));
const wd = (y: number) => {
  const u = (y - strapY0) / (strapY1 - strapY0);
  const base = 0.0178 - 0.0026 * u;
  const tipK = Math.max(0, (y - (strapY1 - 0.007)) / 0.007); // round the end
  return base * Math.sqrt(Math.max(0.02, 1 - tipK * tipK));
};
const ring = (y: number, sign: number) => {
  const w = wd(y) / 2, t = th(y) / 2, z = zc(y), r = Math.min(t * 0.85, w * 0.5);
  const pts: number[][] = [];
  const corners = [[w - r, t - r, 0], [-(w - r), t - r, 90], [-(w - r), -(t - r), 180], [w - r, -(t - r), 270]];
  for (const [cx, cz, a0] of corners)
    for (let i = 0; i <= 3; i++) {
      const a = ((a0 + i * 30) * Math.PI) / 180;
      pts.push([cx + Math.cos(a) * r, sign * y, z + cz + Math.sin(a) * r]);
    }
  return sign > 0 ? pts : pts.reverse();
};
const strapRings = (sign: number) => {
  const rs: number[][][] = [];
  for (let i = 0; i <= 36; i++) rs.push(ring(strapY0 + (i / 36) * (strapY1 - strapY0), sign));
  return "[" + rs.map((r) => P(r)).join(",") + "]";
};
// Stitching: cream thread dashes 1.4 mm in from each edge, on the flat run of the strap.
const stitches = (sign: number) => {
  const at: number[][] = [];
  for (let y = 0.036; y < strapY1 - 0.008; y += 0.0023)
    for (const side of [-1, 1]) at.push([side * (wd(y) / 2 - 0.0014), sign * y, zc(y) + th(y) / 2 - 0.00004]);
  return P(at);
};

export const STEPS: Step[] = [
  {
    thought: "A plinth to stand the watch on: polished black stone, softly rounded.",
    tool: "nb_eval",
    args: { reset: true, code: `units("m")\nplinth = cyl(0.085, 0.014, segs=160) | bevel(0.002, segs=3) | ground() | material("matte_black", base_color=#1d1c1b, roughness=0.24)` },
  },
  {
    thought: "Case first: brushed steel, 42 mm, a softly curved flank; lugs that curve down to the wrist.",
    tool: "nb_eval",
    args: {
      code: `case = revolve(profile=${caseProfile(0.021)}, segs=144) | on(plinth) | material("brushed_steel")\n${lugsCode(0.021, 0.0119)}`,
    },
  },
  {
    thought: "42 mm reads big on a 17 cm wrist. Bring the case down to 40.",
    tool: "nb_eval",
    think: 1700,
    args: {
      code: `case = revolve(profile=${caseProfile(0.02)}, segs=144) | on(plinth) | material("brushed_steel")\n${lugsCode(0.02, 0.0112)}`,
    },
  },
  {
    thought: "A polished bezel with a fine coin edge: ninety cuts around the rim.",
    tool: "nb_eval",
    args: {
      code: `bezel = revolve(profile=[(0,0),(0.0201,0),(0.0201,0.0016),(0.0196,0.0021),(0,0.0021)], segs=180) | cut(cyl(0.0168, 0.01, segs=180)) | cut(box(0.00045, 0.0016, 0.006) | move(0, 0.0207, 0.001) | array_radial(90)) | on(case) | material("chrome")`,
    },
  },
  {
    thought: "Dial in deep forest green; three sub-dials sunk into it at 3, 6 and 9.",
    tool: "nb_eval",
    args: {
      code: `dial_base = cyl(0.0167, 0.0003, segs=160) | on(case) | material("car_paint", base_color=#0f4630, metallic=0.45, roughness=0.3, coat_weight=0.7)\ndial = cyl(0.0167, 0.0003, segs=160) | cut(cyl(0.00405, 0.002, segs=96), at=${P(sub.map((s) => [s[0], s[1], 0]))}) | on(dial_base) | material("car_paint", base_color=#0f4630, metallic=0.45, roughness=0.3, coat_weight=0.7)\n_subface = cyl(0.004, 0.00006, segs=96) | material("car_paint", base_color=#121614, metallic=0.5, roughness=0.32, coat_weight=0.6)\nsubfaces = inst(_subface, at=${P(sub.map((s) => [s[0], s[1], Z.dialTop - 0.0003]))}, prefix="subface")`,
    },
  },
  {
    thought: "Polished rings around each sub-dial.",
    tool: "nb_eval",
    args: { code: `_ring = torus(0.0041, 0.00014, segs=96, minor_segs=12)\nrings = inst(_ring, at=${P(sub.map((s) => [s[0], s[1], Z.dialTop - 0.00014]))}, mat="chrome", prefix="ring")` },
  },
  {
    thought: "Twelve applied indices in yellow gold, double at twelve.",
    tool: "nb_eval",
    args: {
      code: `_index = box(0.0008, 0.0029, 0.0005) | bevel(0.00012)\nidx = inst(_index, at=${idxAt}, rot=${idxRot}, mat="gold", prefix="idx")`,
    },
  },
  {
    thought: "Leaf hands in gold, set to ten past ten.",
    tool: "nb_eval",
    args: {
      code: `hour = extrude(pts=${leaf(0.0092, 0.0016, 0.0018)}, h=0.0002) | rot(0, 0, 58) | move(0, 0, ${Z.hour}) | material("gold")\nminute = extrude(pts=${leaf(0.0142, 0.0012, 0.0022)}, h=0.0002) | rot(0, 0, -54) | move(0, 0, ${Z.minute}) | material("gold")`,
    },
  },
  {
    thought: "The chronograph seconds hand in signal red, long and needle-thin.",
    tool: "nb_eval",
    args: {
      code: `chrono = extrude(pts=${P([[0, -0.004], [0.00028, 0], [0.00008, 0.0158], [-0.00008, 0.0158], [-0.00028, 0]])}, h=0.0002) | rot(0, 0, -12) | move(0, 0, ${Z.chrono}) | material("matte_plastic", base_color=#e0442a, roughness=0.35)\nsubhands = inst(extrude(pts=${P([[0.0002, 0], [0.00005, 0.0034], [-0.00005, 0.0034], [-0.0002, 0]])}, h=0.00015), at=${P(sub.map((s) => [s[0], s[1], Z.dialTop + 0.0001]))}, rot=${P([[0, 0, 40], [0, 0, -120], [0, 0, 200]])}, mat="matte_white", prefix="sub")`,
    },
  },
  {
    thought: "Crown at three, two chronograph pushers either side.",
    tool: "nb_eval",
    args: {
      code: `crown = cyl(0.0028, 0.0032, segs=96) | bevel(0.00035, segs=2) | cut(box(0.00028, 0.0009, 0.0026) | move(0, 0.0029, 0) | array_radial(36)) | rot(0, 90, 0) | move(0.0217, 0, 0.0185) | material("chrome")\nneck = cyl(0.0012, 0.0022, segs=32) | rot(0, 90, 0) | move(0.0201, 0, 0.0185) | material("chrome")\npushers = inst(cyl(0.0012, 0.003, segs=32) | bevel(0.0003) | rot(0, 90, 0), at=${P([[Math.cos(32 * deg) * 0.0203, Math.sin(32 * deg) * 0.0203, 0.0185], [Math.cos(-32 * deg) * 0.0203, Math.sin(-32 * deg) * 0.0203, 0.0185]])}, rot=${P([[0, 0, 32], [0, 0, -32]])}, pivot="center", mat="chrome", prefix="pusher")`,
    },
  },
  {
    thought: "Sapphire crystal, seated in the bezel; the chrono hand must sweep under it.",
    tool: "nb_eval",
    args: {
      code: `crystal = cyl(0.0166, 0.0012, segs=160) | bevel(0.0005, segs=4) | move(0, 0, ${Z.crystal + 0.0006}) | material("clear_glass", roughness=0.0, ior=1.77)\nexpect("gap", chrono, crystal, min=0.0001)`,
    },
  },
  {
    thought: "The check fails: the chrono hand sits inside the crystal. Drop it half a millimetre.",
    tool: "nb_eval",
    think: 1900,
    args: { code: `chrono = chrono | move(0, 0, -0.0005)` },
  },
  {
    thought: "Tan leather straps: thicker at the lugs, tapering, falling onto the stone; cream stitching.",
    tool: "nb_eval",
    args: {
      code: `strap_top = loft(rings=${strapRings(1)}) | material("matte_plastic", base_color=#8a5530, roughness=0.62)\nstrap_bottom = loft(rings=${strapRings(-1)}) | material("matte_plastic", base_color=#8a5530, roughness=0.62)\n_stitch = box(0.00034, 0.001, 0.00016)\nstitch_top = inst(_stitch, at=${stitches(1)}, mat="matte_white", prefix="st_t")\nstitch_bottom = inst(_stitch, at=${stitches(-1)}, mat="matte_white", prefix="st_b")`,
    },
  },
  {
    thought: "Light it like a catalogue shot: black studio, a big soft key from the left, a rim and a strip for the polished steel, a top box for the dial.",
    tool: "nb_eval",
    args: {
      code: `env("solid", color=#0b0c0e, strength=0.35)\nlight_area("key", pos=(-0.11, -0.05, 0.17), target=(0, 0, 0.018), size=(0.16, 0.1), energy=0.6, color=#fff4e8)\nlight_area("rim", pos=(0.06, 0.15, 0.07), target=(0, 0, 0.019), size=(0.02, 0.2), energy=1.1, color=#f2f5ff)\nlight_area("card", pos=(0.12, -0.1, 0.03), target=(0, 0, 0.018), size=(0.12, 0.05), energy=0.1)\nlight_area("top", pos=(0.01, 0.03, 0.22), target=(0, 0, 0.018), size=(0.16, 0.12), energy=0.45)\nlight_area("strip", pos=(-0.07, 0.15, 0.25), target=(0, 0, 0.02), size=(0.3, 0.035), energy=0.3)\ncam("hero", pos=(0.135, -0.18, 0.16), target=(0.0, -0.002, 0.017), lens=70, dof_fstop=16)\nlook("cinema", vignette=0.3, chromatic=0.0, halation=0.25, grain=0.12)`,
    },
  },
  { thought: "Check it from four sides.", tool: "nb_eval", args: { code: "", preview: "quad" } },
  {
    thought: "Path-trace the hero shot.",
    tool: "nb_render",
    think: 900,
    args: { mode: "pathtrace", width: 1920, height: 1080, samples: 256 },
  },
];

/** Pieces for scripts that split this build differently (the two-agent demo). */
export const PARTS = {
  idx: idx.map((a) => ({ a, x: Math.sin(a * deg) * 0.0136, y: Math.cos(a * deg) * 0.0136 })),
  dialTop: Z.dialTop,
  stitchAt: (sign: number) => {
    const at: number[][] = [];
    for (let y = 0.036; y < strapY1 - 0.008; y += 0.0023)
      for (const side of [-1, 1]) at.push([side * (wd(y) / 2 - 0.0014), sign * y, zc(y) + th(y) / 2 - 0.00004]);
    return at;
  },
  P,
};

/** The whole script, for one-shot checks. */
export const SCRIPT = STEPS.filter((s) => s.tool === "nb_eval").map((s) => (s.args as any).code as string).filter(Boolean).join("\n");
