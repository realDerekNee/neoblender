// The demo build: a record player, in the steps an agent would take (incremental nb_eval, reset false).
export type Step = { thought: string; tool: string; args: Record<string, unknown>; think?: number; after?: number };

export const STEPS: Step[] = [
  {
    thought: "Start with the plinth: a walnut slab, slightly rounded, standing on the ground.",
    tool: "nb_eval",
    args: { reset: true, code: 'units("m")\nplinth = box(0.46, 0.36, 0.07) | bevel(0.012) | ground() | material("walnut")' },
  },
  {
    thought: "An aluminium top plate sits flush on the plinth.",
    tool: "nb_eval",
    args: { code: 'deck = box(0.44, 0.34, 0.006) | bevel(0.002) | on(plinth) | material("brushed_aluminum")' },
  },
  {
    thought: "Platter left of centre, so the tonearm has room on the right.",
    tool: "nb_eval",
    args: { code: 'platter = cyl(0.15, 0.022, segs=96) | bevel(0.003) | on(deck) | move(-0.05, 0, 0) | material("brushed_aluminum")' },
  },
  {
    thought: "The record: satin black vinyl on the platter.",
    tool: "nb_eval",
    args: { code: 'record = cyl(0.147, 0.003, segs=96) | on(platter) | material("matte_black", roughness=0.22)' },
  },
  {
    thought: "A vermilion label and a chrome spindle.",
    tool: "nb_eval",
    args: {
      code: 'label = cyl(0.045, 0.0008, segs=64) | on(record) | material("matte_plastic", base_color=#d4532b, roughness=0.45)\nspindle = cyl(0.0035, 0.018, segs=24) | on(label) | material("chrome")',
    },
  },
  {
    thought: "Tonearm pivot, back right corner of the deck.",
    tool: "nb_eval",
    args: { code: 'pivot = cyl(0.022, 0.028, segs=48) | bevel(0.002) | on(deck) | move(0.16, 0.1, 0) | material("chrome")' },
  },
  {
    thought: "Sweep the arm from the pivot over the record.",
    tool: "nb_eval",
    args: {
      code: 'arm = tube(path=[(0.16,0.1,0.099),(0.15,-0.02,0.099),(0.06,-0.078,0.099)], r=0.0035, segs=16) | material("chrome")',
    },
  },
  {
    thought: "Lint says the arm cuts into the record. Lift it 13 mm, clear of the vinyl.",
    tool: "nb_eval",
    think: 1800,
    args: {
      code: 'arm = tube(path=[(0.16,0.1,0.112),(0.15,-0.02,0.112),(0.06,-0.078,0.112)], r=0.0035, segs=16) | material("chrome")\nhead = box(0.018, 0.032, 0.007) | rot(0, 0, 28) | move(0.058, -0.082, 0.108) | material("matte_black")',
    },
  },
  {
    thought: "Counterweight behind the pivot.",
    tool: "nb_eval",
    args: { code: 'weight = cyl(0.014, 0.024, segs=40) | rot(90, 0, 0) | move(0.162, 0.13, 0.112) | material("brushed_steel")' },
  },
  {
    thought: "Two knobs and a warm standby light at the front.",
    tool: "nb_eval",
    args: {
      code: 'speed = cyl(0.013, 0.012, segs=48) | bevel(0.002) | on(deck) | move(0.17, -0.13, 0) | material("chrome")\nstart = cyl(0.013, 0.012, segs=48) | bevel(0.002) | on(deck) | move(0.125, -0.13, 0) | material("chrome")\nled = sphere(0.0032, segs=16) | on(deck) | move(0.2, -0.158, 0) | material("emissive_warm")',
    },
  },
  {
    thought: "Light it: soft studio world, key from the right, rim behind.",
    tool: "nb_eval",
    args: {
      code: 'env("studio_softbox", strength=0.9)\nlight_rig(plinth, roles="key,fill,rim", side="right", type="area", key=3)\ncam("hero", pos=(0.62, -0.7, 0.44), target=(0.0, 0.0, 0.07), lens=50)',
    },
  },
  {
    thought: "Check the whole thing from four sides.",
    tool: "nb_eval",
    args: { code: "", preview: "quad" },
  },
  {
    thought: "Path-trace the hero shot.",
    tool: "nb_render",
    think: 900,
    args: { mode: "pathtrace", width: 1280, height: 720, samples: 32 },
  },
];
