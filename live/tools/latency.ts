// Latency run: relay already running with DELAY_MS; open the POC page in the private Chrome, run the
// simulated agent N times, print per-call stats.   bun tools/latency.ts <label> [runs]
import { openPage, sleep } from "./cdp";
import { $ } from "bun";
const label = process.argv[2] ?? "local";
const runs = Number(process.argv[3] ?? 3);
const p = await openPage();
await p.go("http://127.0.0.1:7788/poc/", { w: 1280, h: 800, dpr: 1 });
await sleep(1500);
const gl = await p.eval(`!!document.createElement('canvas').getContext('webgl2')`);
for (let i = 0; i < runs; i++) await $`bun agent-sim.ts --speed 3`.quiet();
await sleep(1500);
// Drop the history a late viewer is sent on connect: only frames that arrived live count.
const lat: any[] = (await p.eval(`window.__nbLat`)).filter((l: any) => l.toBrowser < 3000);
await p.close();
const pct = (a: number[], q: number) => a.sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(q * a.length))];
const evals = lat.filter((l) => l.tool === "nb_eval");
const renders = lat.filter((l) => l.tool === "nb_render");
const f = (a: any[], k: string) => {
  const v = a.map((l) => l[k]);
  return `p50 ${pct([...v], 0.5).toFixed(1)}  p95 ${pct([...v], 0.95).toFixed(1)}`;
};
const out = {
  label, gl, calls: lat.length,
  eval: { total: f(evals, "total"), engine: f(evals, "engine"), toBrowser: f(evals, "toBrowser"), draw: f(evals, "draw"), kb: f(evals.map((l) => ({ ...l, kb: l.bytes / 1024 })), "kb") },
  render: { total: f(renders, "total"), engine: f(renders, "engine"), kb: f(renders.map((l) => ({ ...l, kb: l.bytes / 1024 })), "kb") },
};
console.log(JSON.stringify(out, null, 1));
await Bun.write(`/tmp/nb-live-lat-${label}.json`, JSON.stringify(lat));
