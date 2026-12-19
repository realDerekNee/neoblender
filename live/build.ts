// Bundle the viewer (three.js included).
const entries = ["directions/darkroom/main.ts"];
const r = await Bun.build({ entrypoints: entries, outdir: "dist", target: "browser", minify: true, naming: "[dir].js", root: "." });
if (!r.success) {
  for (const l of r.logs) console.error(l);
  process.exit(1);
}
for (const o of r.outputs) console.log(o.path.replace(import.meta.dir + "/", ""), (o.size / 1024).toFixed(0) + " KB");
