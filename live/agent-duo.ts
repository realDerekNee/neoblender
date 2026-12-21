// Two scripted agents on one NeoBlender HTTP worker (neoblender serve), as Claude Code and Codex would share a
// session. Each call names its agent; thoughts go to the relay with the agent too.
//   bun agent-duo.ts [--relay http://127.0.0.1:7788] [--port 8765] [--speed 1]
import { spawn } from "node:child_process";
import { OPS, TASK } from "./scenes/watch-duo";

const arg = (k: string, d: string) => {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
};
const RELAY = arg("--relay", "http://127.0.0.1:7788");
const PORT = arg("--port", "8765");
const SPEED = Number(arg("--speed", "1"));
const BIN = arg("--bin", new URL("../target/release/neoblender", import.meta.url).pathname);
const nb = spawn(BIN, ["serve", "--port", PORT], { env: { ...process.env, NEOBLENDER_LIVE: RELAY }, stdio: ["ignore", "ignore", "inherit"] });
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
for (let i = 0; i < 50; i++) {
  if (await fetch(`http://127.0.0.1:${PORT}/health`).then((r) => r.ok).catch(() => false)) break;
  await sleep(100);
}
const note = (b: Record<string, unknown>) => fetch(`${RELAY}/note`, { method: "POST", body: JSON.stringify(b) }).catch(() => {});
await fetch(`${RELAY}/reset`, { method: "POST" }).catch(() => {});
await note({ role: "agent", type: "task", text: TASK, agent: "claude-code" });
const t0 = performance.now();
const wait = async (sec: number) => {
  const d = (sec * 1000) / SPEED - (performance.now() - t0);
  if (d > 0) await sleep(d);
};
// Calls are made one at a time in time order (the worker is single-threaded anyway); thoughts arrive ~0.5 s ahead.
for (const op of OPS) {
  if (op.thought) {
    await wait(op.at - 0.5);
    await note({ role: "agent", type: "thought", text: op.thought, agent: op.agent });
  }
  await wait(op.at);
  const t = performance.now();
  const r = await fetch(`http://127.0.0.1:${PORT}${op.path ?? "/eval"}`, { method: "POST", body: JSON.stringify({ reset: false, ...op.body, agent: op.agent }) });
  const ms = performance.now() - t;
  const txt = op.path === "/render" ? `${(await r.arrayBuffer()).byteLength} B png` : await r.json().then((j: any) => (j.ok === false ? "FAILED " + String(j.error).slice(0, 140) : (j.expect_text ?? "ok").split("\n")[0].slice(0, 90)));
  console.log(`${op.at.toFixed(2)} ${op.agent.padEnd(11)} ${ms.toFixed(1).padStart(7)} ms ${txt}`);
}
// The engine's live tap encodes and sends in the background (a render becomes a JPEG first): let it finish.
await new Promise((r) => setTimeout(r, 2500));
await note({ role: "agent", type: "done", text: "Done.", agent: "claude-code" });
nb.kill();
process.exit(0);
