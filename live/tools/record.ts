// Record a page as a video with Chrome's screencast, then a contact sheet (one frame every 2 s).
//   bun tools/record.ts <url> <out-basename> [seconds=28] [w=1920] [h=1080] [port=9871]
// Writes <out>.mp4 (H.264, 30 fps) and <out>-sheet.jpg.
import { openPage, sleep } from "./cdp";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { $ } from "bun";

const [url, out, secs = "28", w = "1920", h = "1080", port = "9871"] = process.argv.slice(2);
const dir = `${out}.frames`;
rmSync(dir, { recursive: true, force: true });
mkdirSync(dir, { recursive: true });
const p = await openPage(Number(port));
await p.send("Emulation.setDeviceMetricsOverride", { width: +w, height: +h, deviceScaleFactor: 1, mobile: false });
const frames: { file: string; t: number }[] = [];
let n = 0;
p.on("Page.screencastFrame", async (f: any) => {
  const file = `${dir}/${String(n++).padStart(5, "0")}.jpg`;
  writeFileSync(file, Buffer.from(f.data, "base64"));
  frames.push({ file, t: f.metadata.timestamp });
  p.send("Page.screencastFrameAck", { sessionId: f.sessionId });
});
await p.send("Page.navigate", { url });
await sleep(700); // first paint
await p.send("Page.startScreencast", { format: "jpeg", quality: 92, maxWidth: +w, maxHeight: +h, everyNthFrame: 1 });
await sleep(Number(secs) * 1000);
await p.send("Page.stopScreencast");
await sleep(300);
await p.close();
if (frames.length < 2) throw new Error("no frames");
// Variable-rate frames → constant 30 fps with the concat demuxer's durations.
const t0 = frames[0].t;
let list = "";
for (let i = 0; i < frames.length; i++) {
  const d = i + 1 < frames.length ? frames[i + 1].t - frames[i].t : 1 / 30;
  list += `file '${frames[i].file.split("/").pop()}'\nduration ${Math.max(0.001, d).toFixed(4)}\n`;
}
list += `file '${frames[frames.length - 1].file.split("/").pop()}'\n`;
writeFileSync(`${dir}/list.txt`, list);
const total = frames[frames.length - 1].t - t0;
await $`ffmpeg -loglevel error -y -f concat -safe 0 -i ${dir}/list.txt -vf fps=30,format=yuv420p -c:v libx264 -preset slow -crf 18 -movflags +faststart ${out}.mp4`;
// One frame every 2 s, laid out 4 across.
const count = Math.ceil(total / 2);
const rows = Math.ceil(count / 4);
await $`ffmpeg -loglevel error -y -i ${out}.mp4 -vf fps=1/2,scale=640:-1,tile=4x${rows}:padding=8:margin=8:color=0x101012 -frames:v 1 -q:v 3 ${out}-sheet.jpg`;
rmSync(dir, { recursive: true, force: true });
console.log(JSON.stringify({ out: `${out}.mp4`, frames: frames.length, seconds: +total.toFixed(1), fps: +(frames.length / total).toFixed(1) }));
