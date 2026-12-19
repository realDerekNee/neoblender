// Latency through a room: engine → relay (localhost) → room (one WebSocket, DELAY_MS each way) → viewers.
// For each delay: a viewer watches from the start, the scripted two-agent build runs, a second viewer joins
// late (~15 s in). Records per call: call → on screen, relay → browser; bytes per step; late-join cost.
//   bun tools/latency-room.ts [--delays 0,40,80] [--bin path/to/neoblender] [--page directions/.room-test/] [--out dir]
// Ports: room 7790, relay 7791, worker 8781, Chrome 9874 (started and stopped here).
import { openPage, sleep } from "./cdp";
import { spawn, type ChildProcess } from "node:child_process";
import { mkdirSync, writeFileSync, rmSync } from "node:fs";

const arg = (k: string, d: string) => {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
};
const LIVE = new URL("..", import.meta.url).pathname;
const delays = arg("--delays", "0,40,80").split(",").map(Number);
const BIN = arg("--bin", LIVE + "../target/release/neoblender");
const PAGE = arg("--page", "directions/darkroom/");
const OUT = arg("--out", `${process.env.HOME}/Documents/flowith/neoblender-live/round4/latency`);
const CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
mkdirSync(OUT, { recursive: true });

const run = (cmd: string, args: string[], env: Record<string, string> = {}): ChildProcess =>
  spawn(cmd, args, { cwd: LIVE, env: { ...process.env, ...env }, stdio: ["ignore", "ignore", "inherit"] });
const until = async (url: string) => {
  for (let i = 0; i < 60; i++) {
    if (await fetch(url).then((r) => r.ok).catch(() => false)) return;
    await sleep(100);
  }
  throw new Error("not up: " + url);
};

function startChrome() {
  rmSync("/tmp/nb-live-chrome-room", { recursive: true, force: true });
  return spawn(CHROME, ["--headless=new", "--remote-debugging-port=9874", "--user-data-dir=/tmp/nb-live-chrome-room", "--use-angle=metal", "--enable-gpu",
    "--ignore-gpu-blocklist", "--disable-domain-blocking-for-3d-apis", "--disable-gpu-process-crash-limit", "--no-first-run", "--no-default-browser-check", "--hide-scrollbars", "about:blank"], { stdio: "ignore" });
}

const pct = (a: number[], q: number) => (a.length ? [...a].sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(q * a.length))] : NaN);

async function once(delay: number) {
  const room = run("bun", ["room.ts"], { PORT: "7790", DELAY_MS: String(delay) });
  await until("http://127.0.0.1:7790/health");
  const relay = run("bun", ["relay.ts"], { PORT: "7791", UPSTREAM: "ws://127.0.0.1:7790/rooms/duo/up" });
  await until("http://127.0.0.1:7791/health");
  const url = `http://127.0.0.1:7790/${PAGE}?room=duo&theme=dark`;
  const v1 = await openPage(9874);
  await v1.go(url, { w: 1280, h: 800, dpr: 1 });
  await sleep(2500);
  const t0 = Date.now();
  const agents = run("bun", ["agent-duo.ts", "--relay", "http://127.0.0.1:7791", "--port", "8781", "--bin", BIN]);
  const done = new Promise((r) => agents.on("exit", r));
  await sleep(15000);
  const v2 = await openPage(9874);
  await v2.go(url, { w: 1280, h: 800, dpr: 1 });
  await done;
  await sleep(3000);
  const lost = async (p: Awaited<ReturnType<typeof openPage>>) =>
    p.errors.some((e) => /WebGL context/i.test(e)) || (await p.eval(`!!globalThis.__app?.view.renderer.getContext().isContextLost()`));
  const lat1: any[] = (await v1.eval(`globalThis.__nbLat ?? []`)) ?? [];
  const join2: any = await v2.eval(`globalThis.__roomJoin ?? null`);
  const steps2: number = await v2.eval(`globalThis.__app?.sess.steps.length ?? 0`);
  const steps1: number = await v1.eval(`globalThis.__app?.sess.steps.length ?? 0`);
  const wasLost = (await lost(v1)) || (await lost(v2));
  await v1.close();
  await v2.close();
  const log = await (await fetch("http://127.0.0.1:7790/rooms/duo/log")).json();
  const rooms = await (await fetch("http://127.0.0.1:7790/rooms")).json();
  room.kill();
  relay.kill();
  await sleep(500);
  // Live calls only (not history a late viewer is sent).
  const live = lat1.filter((l) => l.toBrowser < 5000 + delay * 2);
  const calls = log.log.filter((x: any) => x.kind === "call");
  const sizes = calls.map((x: any) => x.size);
  const upLeg = calls.map((x: any) => x.tRoom - x.tRelay);
  return {
    delay,
    wasLost,
    seconds: (Date.now() - t0) / 1000,
    viewer1: { steps: steps1, calls: live.length, total: { p50: pct(live.map((l) => l.total), 0.5), p95: pct(live.map((l) => l.total), 0.95) }, relayToBrowser: { p50: pct(live.map((l) => l.toBrowser), 0.5), p95: pct(live.map((l) => l.toBrowser), 0.95) } },
    relayToRoom: { p50: pct(upLeg, 0.5), p95: pct(upLeg, 0.95) },
    bytesPerStep: { p50: pct(sizes, 0.5), p95: pct(sizes, 0.95), max: Math.max(...sizes), total: sizes.reduce((a: number, b: number) => a + b, 0) },
    lateJoin: join2 && {
      steps: steps2,
      historyFrames: join2.historyFrames,
      historyBytes: join2.historyBytes,
      openToHistoryEndMs: join2.historyEndAt - join2.openAt,
      openToPaintedMs: join2.paintedAt - join2.openAt,
    },
    room: rooms,
    raw: { lat: live, sizes },
  };
}

const chrome = startChrome();
await sleep(2000);
const results: any[] = [];
for (const d of delays) {
  let r = await once(d);
  if (r.wasLost) {
    console.error(`delay ${d}: WebGL lost, retrying once`);
    await sleep(3000);
    r = await once(d);
  }
  console.log(JSON.stringify({ ...r, raw: undefined, room: undefined }));
  results.push(r);
}
chrome.kill();
writeFileSync(`${OUT}/latency-room.json`, JSON.stringify(results, null, 1));
const kb = (b: number) => (b / 1024).toFixed(1);
let md = `# 云端房间延迟（本机模拟）\n\n引擎 → 本机中转 → 房间（WebSocket，单向延迟 DELAY_MS，上下行各一次）→ 浏览器。脚本双 Agent 建表（34 次调用）。\n\n`;
md += `| 单向延迟 | 调用→画面 p50 / p95 | 中转→浏览器 p50 | 中转→房间 p50 | 每步字节 p50 / p95 / 最大 | 迟到者：历史帧 / 字节 / 到画面 |\n|---|---|---|---|---|---|\n`;
for (const r of results) {
  const j = r.lateJoin;
  md += `| ${r.delay} ms | ${r.viewer1.total.p50.toFixed(0)} / ${r.viewer1.total.p95.toFixed(0)} ms | ${r.viewer1.relayToBrowser.p50.toFixed(0)} ms | ${r.relayToRoom.p50.toFixed(0)} ms | ${kb(r.bytesPerStep.p50)} / ${kb(r.bytesPerStep.p95)} / ${kb(r.bytesPerStep.max)} KB | ${j ? `${j.historyFrames} / ${kb(j.historyBytes)} KB / ${j.openToPaintedMs.toFixed(0)} ms` : "—"} |\n`;
}
writeFileSync(`${OUT}/latency-room.md`, md);
console.log(md);
process.exit(0);
