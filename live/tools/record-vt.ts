// Frame-exact recording: a clock shim makes the page's time (performance.now, Date.now, timers, animation
// frames) advance exactly 1/30 s per captured frame, so the video is smooth however busy the GPU is (shared
// machines). CSS transitions are slowed to match. Then a contact sheet, one frame every 2 s.
//   bun tools/record-vt.ts <url> <out-basename> [seconds=30] [w=1920] [h=1080] [port=9871]
import { openPage, sleep } from "./cdp";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { $ } from "bun";

const [url, out, secs = "30", w = "1920", h = "1080", port = "9871"] = process.argv.slice(2);
const keep = !!process.env.KEEP_FRAMES;
const fps = 30;
const dt = 1000 / fps;
const SHIM = `(() => {
  let vt = 0; const base = Date.now();
  performance.now = () => vt; Date.now = () => base + vt;
  let id = 1; const timers = new Map(); let rafs = [];
  window.setTimeout = (fn, ms, ...a) => { const i = id++; timers.set(i, { at: vt + Math.max(0, +ms || 0), fn, a }); return i; };
  window.setInterval = (fn, ms, ...a) => { const i = id++; timers.set(i, { at: vt + Math.max(1, +ms || 1), fn, a, every: Math.max(1, +ms || 1) }); return i; };
  window.clearTimeout = window.clearInterval = (i) => timers.delete(i);
  const realRAF = window.requestAnimationFrame.bind(window);
  window.__presented = () => new Promise((r) => realRAF(() => realRAF(r))); // two real frames: what was drawn is on screen
  window.requestAnimationFrame = (fn) => { rafs.push(fn); return rafs.length; };
  window.cancelAnimationFrame = () => {};
  window.__advance = (ms) => {
    const target = vt + ms;
    for (let guard = 0; guard < 10000; guard++) {
      let best = null;
      for (const [i, t] of timers) if (t.at <= target && (!best || t.at < best[1].at)) best = [i, t];
      if (!best) break;
      const [i, t] = best; vt = Math.max(vt, t.at);
      if (t.every) t.at += t.every; else timers.delete(i);
      try { typeof t.fn === "function" ? t.fn(...t.a) : 0; } catch (e) { console.error(e); }
    }
    vt = target;
    const cbs = rafs; rafs = [];
    for (const f of cbs) try { f(vt); } catch (e) { console.error(e); }
    return vt;
  };
})();`;

const dir = `${out}.frames`;
const total = Math.round(Number(secs) * fps);

/** One take; false when the page lost its WebGL context (a GPU reset elsewhere on the machine). */
async function take(): Promise<boolean> {
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const p = await openPage(Number(port));
  await p.send("Emulation.setDeviceMetricsOverride", { width: +w, height: +h, deviceScaleFactor: 1, mobile: false });
  await p.send("Page.addScriptToEvaluateOnNewDocument", { source: SHIM });
  await p.send("Animation.enable");
  await p.send("Page.navigate", { url });
  await sleep(2500); // fetch the recording, compile shaders (page time stands still)
  let mark = performance.now();
  for (let i = 0; i < total; i++) {
    await p.send("Runtime.evaluate", { expression: `__advance(${dt})` });
    // Wait until the browser has really presented the frame: in long runs on a busy GPU, the heaviest frame (the
    // first part: shader compiles, shadows) was sometimes captured as a block pattern before it was drawn.
    await p.eval("__presented()");
    const r = await p.send("Page.captureScreenshot", { format: "jpeg", quality: 92 });
    writeFileSync(`${dir}/${String(i).padStart(5, "0")}.jpg`, Buffer.from(r.result.data, "base64"));
    if (i % 15 === 14) {
      // CSS transitions run on real time: slow them to the page's clock.
      const real = (performance.now() - mark) / 15;
      mark = performance.now();
      await p.send("Animation.setPlaybackRate", { playbackRate: Math.min(1, dt / real) });
      const lost = await p.eval(`(() => { const v = globalThis.__app?.view; return !!(v && v.renderer.getContext().isContextLost()); })()`);
      if (lost || p.errors.some((e) => /WebGL context/i.test(e))) {
        console.error(`context lost at frame ${i}; retaking`);
        await p.close();
        return false;
      }
    }
    if (i % 150 === 0) console.error(`frame ${i}/${total}`);
    if (process.env.PROBE && i % 15 === 0) console.error(`probe ${i}`, await p.eval(process.env.PROBE)); // debugging: an expression to log
  }
  await p.close();
  return true;
}
let ok = false;
for (let attempt = 0; attempt < 4 && !ok; attempt++) {
  ok = await take();
  if (!ok) {
    await sleep(4000);
    // A Chrome whose GPU process gave up needs a restart: start a fresh one on the same port.
    const t = await openPage(Number(port));
    const gl = await t.eval(`!!document.createElement("canvas").getContext("webgl2")`);
    await t.close();
    if (!gl) {
      await $`pkill -f "remote-debugging-port=${port}"`.nothrow();
      await sleep(1500);
      Bun.spawn(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=/tmp/nb-live-chrome-${port}-${Date.now()}`, "--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist", "--disable-domain-blocking-for-3d-apis", "--disable-gpu-process-crash-limit", "--no-first-run", "--hide-scrollbars", "about:blank"], { stdout: "ignore", stderr: "ignore" });
      await sleep(2500);
    }
  }
}
if (!ok) throw new Error("WebGL kept getting lost");
await $`ffmpeg -loglevel error -y -framerate ${fps} -i ${dir}/%05d.jpg -vf format=yuv420p -c:v libx264 -preset slow -crf 18 -movflags +faststart ${out}.mp4`;
const rows = Math.ceil(Number(secs) / 2 / 4);
await $`ffmpeg -loglevel error -y -i ${out}.mp4 -vf fps=1/2,scale=640:-1,tile=4x${rows}:padding=8:margin=8:color=0x101012 -frames:v 1 -q:v 3 ${out}-sheet.jpg`;
if (!keep) rmSync(dir, { recursive: true, force: true });
console.log(JSON.stringify({ out: `${out}.mp4`, frames: total, fps }));
