// The demo build: a chronograph on a stone plinth, in the steps an agent would take (incremental nb_eval).
// Units are metres. Dial plane faces +Z. Story beats: a size change (42 → 40 mm), a lint catch (the chrono
// hand cuts into the crystal) and its fix.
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

export const STEPS: Step[] = [
  {
    thought: "A plinth to stand the watch on: dark Nero stone, softly rounded.",
    tool: "nb_eval",
    args: { reset: true, code: `units("m")\nplinth = cyl(0.085, 0.014, segs=160) | bevel(0.002, segs=3) | ground() | material("stone", base_color=#3a3633, color2=#2f2b28, roughness=0.42, tex="noise", scale=30)` },
  },
  {
    thought: "Case first: brushed steel, 42 mm, lugs cut from the same block.",
    tool: "nb_eval",
    args: {
      code: `case = cyl(0.021, 0.0085, segs=160) | union(box(0.0046, 0.013, 0.0052) | bevel(0.0009, segs=2), at=${P([[0.0118, 0.021, -0.0012], [-0.0118, 0.021, -0.0012], [0.0118, -0.021, -0.0012], [-0.0118, -0.021, -0.0012]])}) | on(plinth) | material("brushed_steel")`,
    },
  },
  {
    thought: "42 mm reads big on a 17 cm wrist. Bring the case down to 40.",
    tool: "nb_eval",
    think: 1700,
    args: {
      code: `case = cyl(0.02, 0.0085, segs=160) | union(box(0.0046, 0.013, 0.0052) | bevel(0.0009, segs=2), at=${P([[0.0112, 0.0202, -0.0012], [-0.0112, 0.0202, -0.0012], [0.0112, -0.0202, -0.0012], [-0.0112, -0.0202, -0.0012]])}) | on(plinth) | material("brushed_steel")`,
    },
  },
  {
    thought: "A polished bezel with a fine coin edge: ninety cuts around the rim.",
    tool: "nb_eval",
    args: {
      code: `bezel = cyl(0.0201, 0.0021, segs=180) | cut(cyl(0.0168, 0.01, segs=160)) | cut(box(0.00045, 0.0016, 0.006) | move(0, 0.0207, 0) | array_radial(90)) | on(case) | material("chrome")`,
    },
  },
  {
    thought: "Dial in deep forest green, three recessed sub-dials at 3, 6 and 9.",
    tool: "nb_eval",
    args: {
      code: `dial = cyl(0.0167, 0.0006, segs=160) | cut(cyl(0.0043, 0.0006, segs=96), at=${P(sub.map((s) => [s[0], s[1], 0.0003]))}) | on(case) | material("car_paint", base_color=#18382c, metallic=0.55, roughness=0.32, coat_weight=0.6)`,
    },
  },
  {
    thought: "Polished rings around each sub-dial.",
    tool: "nb_eval",
    args: { code: `_ring = torus(0.0043, 0.00018, segs=96, minor_segs=12)\nrings = inst(_ring, at=${P(sub.map((s) => [s[0], s[1], Z.dialTop - 0.0002]))}, mat="chrome", prefix="ring")` },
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
      code: `crown = cyl(0.0029, 0.0034, segs=48) | cut(box(0.0004, 0.002, 0.004) | move(0, 0.0029, 0) | array_radial(24)) | bevel(0.0003) | rot(0, 90, 0) | move(0.0214, 0, 0.0185) | material("chrome")\npushers = inst(cyl(0.0012, 0.003, segs=32) | bevel(0.0003) | rot(0, 90, 0), at=${P([[Math.cos(32 * deg) * 0.0203, Math.sin(32 * deg) * 0.0203, 0.0185], [Math.cos(-32 * deg) * 0.0203, Math.sin(-32 * deg) * 0.0203, 0.0185]])}, rot=${P([[0, 0, 32], [0, 0, -32]])}, pivot="center", mat="chrome", prefix="pusher")`,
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
    thought: "Tan leather straps, tucked between the lugs.",
    tool: "nb_eval",
    args: {
      code: `strap_top = box(0.0172, 0.05, 0.0034) | bevel(0.0013, segs=3) | move(0, 0.0455, ${Z.plinth + 0.0017}) | material("matte_plastic", base_color=#8a5530, roughness=0.62)\nstrap_bottom = box(0.0172, 0.05, 0.0034) | bevel(0.0013, segs=3) | move(0, -0.0455, ${Z.plinth + 0.0017}) | material("matte_plastic", base_color=#8a5530, roughness=0.62)`,
    },
  },
  {
    thought: "Light it like a catalogue shot: dark studio, key from the right, a top light for the steel.",
    tool: "nb_eval",
    args: {
      code: `env("dark_studio", strength=0.6)\nlight_rig(case, roles="all", side="right", type="area", key=4)\ncam("hero", pos=(0.15, -0.19, 0.15), target=(0.0, 0.002, 0.017), lens=80, dof_fstop=11)`,
    },
  },
  { thought: "Check it from four sides.", tool: "nb_eval", args: { code: "", preview: "quad" } },
  {
    thought: "Path-trace the hero shot.",
    tool: "nb_render",
    think: 900,
    args: { mode: "pathtrace", width: 1440, height: 810, samples: 32 },
  },
];

/** The whole script, for one-shot checks. */
export const SCRIPT = STEPS.filter((s) => s.tool === "nb_eval").map((s) => (s.args as any).code as string).filter(Boolean).join("\n");
