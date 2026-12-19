// Bundle the proof-of-concept page and the design directions (three.js included).
const entries = ["poc/main.ts", "directions/stage/main.ts", "directions/studio/main.ts", "directions/film/main.ts", "directions/darkroom/main.ts", "directions/drawing/main.ts", "directions/assembly/main.ts"].filter((p) => Bun.file(p).size > 0);
const r = await Bun.build({ entrypoints: entries, outdir: "dist", target: "browser", minify: true, naming: "[dir].js", root: "." });
if (!r.success) {
  for (const l of r.logs) console.error(l);
  process.exit(1);
}
for (const o of r.outputs) console.log(o.path.replace(import.meta.dir + "/", ""), (o.size / 1024).toFixed(0) + " KB");
