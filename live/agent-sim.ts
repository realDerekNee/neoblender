// A scripted stand-in for an agent: drives `neoblender mcp` over stdio exactly as Claude Code / Codex would
// (JSON-RPC tools/call), one step at a time, and posts what it is "thinking" to the relay before each call.
// Nothing here is special to the live view: the engine's live tap (NEOBLENDER_LIVE) does the watching.
//
//   bun agent-sim.ts [--speed 1] [--relay http://127.0.0.1:7788] [--bin ../target/release/neoblender]
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
const SCENE = (() => { const i = process.argv.indexOf("--scene"); return i > 0 ? process.argv[i + 1] : "watch"; })();
const { STEPS, TASK } = await import(`./scenes/${SCENE}.ts`);

const arg = (k: string, d: string) => {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
};
const SPEED = Number(arg("--speed", "1"));
const RELAY = arg("--relay", "http://127.0.0.1:7788");
const BIN = arg("--bin", new URL("../target/release/neoblender", import.meta.url).pathname);

const nb = spawn(BIN, ["mcp"], {
  env: { ...process.env, NEOBLENDER_LIVE: RELAY, NEOBLENDER_LIVE_SOURCE: "agent-sim" },
  stdio: ["pipe", "pipe", "inherit"],
});
const pending = new Map<number, (v: any) => void>();
createInterface({ input: nb.stdout! }).on("line", (line) => {
  const msg = JSON.parse(line);
  pending.get(msg.id)?.(msg);
  pending.delete(msg.id);
});
let nextId = 1;
function rpc(method: string, params: unknown): Promise<any> {
  const id = nextId++;
  nb.stdin!.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
  return new Promise((res) => pending.set(id, res));
}
const note = (body: Record<string, unknown>) =>
  fetch(`${RELAY}/note`, { method: "POST", body: JSON.stringify(body) }).catch(() => {});
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms / SPEED));

await rpc("initialize", { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "agent-sim", version: "0" } });
await fetch(`${RELAY}/reset`, { method: "POST" }).catch(() => {});
await note({ role: "agent", type: "task", text: TASK ?? "A record player in walnut and brushed aluminium, studio-lit." });
await sleep(900);

const timings: { step: number; tool: string; ms: number }[] = [];
for (const [i, s] of STEPS.entries()) {
  // Thinking arrives a little before the call, as it does with a real model streaming its reasoning.
  await note({ role: "agent", type: "thought", text: s.thought, step: i + 1 });
  await sleep(s.think ?? 1400);
  const t0 = performance.now();
  const res = await rpc("tools/call", { name: s.tool, arguments: s.args });
  const ms = performance.now() - t0;
  timings.push({ step: i + 1, tool: s.tool, ms });
  const text = res.result?.content?.find((c: any) => c.type === "text")?.text ?? "";
  if (res.result?.isError) console.error(`step ${i + 1} failed:\n${text}`);
  else console.log(`step ${i + 1} ${s.tool} ${ms.toFixed(1)} ms  ${text.split("\n")[0].slice(0, 90)}`);
  await sleep(s.after ?? 600);
}
await note({ role: "agent", type: "done", text: "Done." });
console.log(JSON.stringify({ timings }));
nb.stdin!.end();
setTimeout(() => process.exit(0), 300);
