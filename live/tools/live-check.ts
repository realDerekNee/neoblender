// Does a real viewer ever see a broken frame? Opens the page in real time (no clock shim, nothing recorded by
// stepping it), keeps the browser's own screencast of the frames it presents, and reads back the WebGL frames
// around the first part's arrival (where long frame-exact recordings sometimes caught a block pattern).
//   bun tools/live-check.ts <out-dir> [runs=3] [query="theme=dark&speed=1&once=1"] [seconds=32]
import { openPage, sleep } from "./cdp";
import { mkdirSync, writeFileSync } from "node:fs";
import { $ } from "bun";

const [out = "/tmp/live-check", runsArg = "3", query = "theme=dark&speed=1&once=1", secsArg = "32"] = process.argv.slice(2);
const runs = Number(runsArg), secs = Number(secsArg);
const URL = `http://127.0.0.1:7788/directions/darkroom/?${query}`;

// Wrap the page's own render: after each composer render, the default framebuffer holds what is about to be
// shown. Around the first part (3 frames before, 15 after) read it back and keep simple statistics.
const PROBE = `(() => {
  const v = __nb.view, r = v.renderer, gl = r.getContext();
  const orig = v.composer.render.bind(v.composer);
  const out = (window.__probe = { frames: [], firstPartFrame: -1 });
  let n = 0, ring = [];
  const stats = () => {
    const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
    const px = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px);
    let s = 0, s2 = 0, bright = 0, cnt = 0;
    for (let i = 0; i < px.length; i += 4 * 7) { const l = 0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]; s += l; s2 += l * l; if (l > 40) bright++; cnt++; }
    const m = s / cnt;
    return { mean: +m.toFixed(2), std: +Math.sqrt(Math.max(0, s2 / cnt - m * m)).toFixed(2), bright: +(bright / cnt).toFixed(4) };
  };
  v.composer.render = (dt) => {
    orig(dt);
    n++;
    if (out.firstPartFrame < 0) {
      ring.push({ n, parts: v.parts.size, ...stats() });
      if (ring.length > 3) ring.shift();
      if (v.parts.size > 0) { out.firstPartFrame = n; out.frames.push(...ring); }
    } else if (n - out.firstPartFrame <= 15) {
      out.frames.push({ n, parts: v.parts.size, ...stats() });
    }
  };
  return "ok";
})()`;

mkdirSync(out, { recursive: true });
const report: any[] = [];
for (let run = 1; run <= runs; run++) {
  const dir = `${out}/run-${run}`;
  mkdirSync(dir, { recursive: true });
  const p = await openPage();
  let k = 0;
  p.on("Page.screencastFrame", (f: any) => {
    writeFileSync(`${dir}/${String(k++).padStart(5, "0")}.jpg`, Buffer.from(f.data, "base64"));
    p.send("Page.screencastFrameAck", { sessionId: f.sessionId });
  });
  await p.send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
  await p.send("Page.startScreencast", { format: "jpeg", quality: 85, maxWidth: 1920, maxHeight: 1080, everyNthFrame: 1 });
  await p.send("Page.navigate", { url: URL });
  for (let t = 0; t < 100; t++) {
    if (await p.eval(`!!globalThis.__nb`)) break;
    await sleep(50);
  }
  if (process.env.INJECT) await p.eval(process.env.INJECT); // e.g. undo a fix, to see what viewers saw before it
  await p.eval(PROBE);
  await sleep(secs * 1000);
  await p.send("Page.stopScreencast");
  const probe = await p.eval(`JSON.stringify(globalThis.__probe)`);
  const lost = p.errors.some((e) => /WebGL context|context lost/i.test(e));
  await p.close();
  // Presented frames: the biggest one-frame jumps (a broken frame differs sharply from both neighbours).
  await $`ffmpeg -loglevel error -y -framerate 30 -i ${dir}/%05d.jpg -vf scale=320:-1,tblend=all_mode=difference,signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=${dir}/diff.txt -f null -`.quiet();
  const v = (await Bun.file(`${dir}/diff.txt`).text()).split("\n").filter((l) => l.includes("YAVG")).map((l) => Number(l.split("=")[1]));
  const spikes: number[] = [];
  for (let i = 1; i < v.length - 1; i++) if (v[i] > 4 && v[i + 1] > 4 && v[i] > 3 * (v[i - 1] + 0.3)) spikes.push(i + 1);
  report.push({ run, presented: k, lost, spikes, probe: JSON.parse(probe ?? "null") });
  console.log(JSON.stringify({ run, presented: k, lost, spikes }));
}
writeFileSync(`${out}/report.json`, JSON.stringify(report, null, 1));
process.exit(0);
