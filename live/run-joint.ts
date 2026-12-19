// The real joint build: one `neoblender serve` worker, one recording relay, Claude Code and Codex at once.
//   bun live/run-joint.ts [--relay-port 7792] [--http-port 8782] [--minutes 14] [--record recordings/real.nbl]
import { spawn } from "node:child_process";
import { copyFileSync, existsSync, mkdirSync } from "node:fs";
import { join, resolve } from "node:path";

const arg = (k: string, d: string) => {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
};
const RP = arg("--relay-port", "7792"), HP = arg("--http-port", "8782"), MIN = arg("--minutes", "14");
const RECORD = arg("--record", "recordings/real.nbl");
const LIVE = import.meta.dir, ROOT = resolve(LIVE, "..");
const OUT = join(process.env.HOME!, "Documents/flowith/neoblender-live/round4");
mkdirSync(join(OUT, "agents"), { recursive: true });
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const relayUrl = `http://127.0.0.1:${RP}`, httpUrl = `http://127.0.0.1:${HP}`;

const relay = spawn("bun", ["relay.ts"], { cwd: LIVE, env: { ...process.env, PORT: RP, RECORD }, stdio: "ignore" });
const worker = spawn(join(ROOT, "target/release/neoblender"), ["serve", "--port", HP], { env: { ...process.env, NEOBLENDER_LIVE: relayUrl }, stdio: "ignore" });
for (let i = 0; i < 50; i++) {
  const ok = (await fetch(`${relayUrl}/health`).then((r) => r.ok).catch(() => false)) && (await fetch(`${httpUrl}/health`).then((r) => r.ok).catch(() => false));
  if (ok) break;
  await sleep(200);
}
await fetch(`${relayUrl}/reset`, { method: "POST" });
const t0 = Date.now();
const run = (agent: string, prompt: string) =>
  new Promise<string>((res) => {
    const p = spawn("bun", ["live/agent-live.ts", "--agent", agent, "--prompt", prompt, "--relay", relayUrl, "--http", httpUrl, "--minutes", MIN, "--done", "0", "--out", join(OUT, "agents")], { cwd: ROOT, stdio: ["ignore", "pipe", "inherit"] });
    let last = "";
    p.stdout!.on("data", (d) => {
      process.stdout.write(d);
      last = String(d).trim().split("\n").pop() ?? last;
    });
    p.on("exit", () => res(last));
  });
const [cc, cx] = await Promise.all([run("claude-code", "live/prompts/joint-claude.md"), run("codex", "live/prompts/joint-codex.md")]);
await fetch(`${relayUrl}/note`, { method: "POST", body: JSON.stringify({ role: "agent", type: "done", text: "Done.", agent: "claude-code" }) });
await sleep(800);
worker.kill();
relay.kill();
const fin = join(ROOT, "live/.agent-tmp/final.png");
if (existsSync(fin)) copyFileSync(fin, join(OUT, "real-final.png"));
console.log(JSON.stringify({ wallSeconds: Math.round((Date.now() - t0) / 1000), claude: cc, codex: cx }));
