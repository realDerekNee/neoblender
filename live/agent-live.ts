// Run one REAL agent (Claude Code or Codex) headless on a shared NeoBlender session and stream what it
// thinks to the live relay, as the thought channel the viewer shows next to the agent's sprite.
//   bun live/agent-live.ts --agent claude-code|codex --prompt live/prompts/joint-claude.md
//       [--relay http://127.0.0.1:7792] [--http http://127.0.0.1:8782] [--minutes 12] [--out <dir>]
// The agent works with `node live/bin/nb.ts …` (NB_HTTP/NB_AGENT are set for it). Thoughts: Claude's text
// blocks and its Bash tool descriptions; Codex's agent messages and reasoning summaries. Raw events are kept.
import { spawn } from "node:child_process";
import { mkdirSync, readFileSync, createWriteStream, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { join, resolve } from "node:path";

const arg = (k: string, d: string) => {
  const i = process.argv.indexOf(k);
  return i > 0 ? process.argv[i + 1] : d;
};
const AGENT = arg("--agent", "claude-code");
const PROMPT_FILE = arg("--prompt", "live/prompts/toy-claude.md");
const RELAY = arg("--relay", "http://127.0.0.1:7792");
const HTTP = arg("--http", "http://127.0.0.1:8782");
const MINUTES = Number(arg("--minutes", "12"));
const DONE = arg("--done", "1") !== "0"; // a joint run posts one "done" itself, after every agent has finished
const OUT = arg("--out", join(process.env.HOME!, "Documents/flowith/neoblender-live/round4/agents"));
const ROOT = resolve(import.meta.dir, ".."); // the repo (worktree) root: SKILL.md, live/bin/nb.ts
mkdirSync(OUT, { recursive: true });
mkdirSync(join(ROOT, "live/.agent-tmp"), { recursive: true });

const prompt = readFileSync(resolve(ROOT, PROMPT_FILE), "utf8");
const task = (prompt.match(/^Task:\s*(.+)$/m)?.[1] ?? "Build together.").trim();
const stamp = new Date().toISOString().replace(/[:.]/g, "-");
const raw = createWriteStream(join(OUT, `${AGENT}-${stamp}.jsonl`));
const t0 = Date.now();
const stats = { agent: AGENT, prompt: PROMPT_FILE, thoughts: 0, nbCalls: 0, nbErrors: 0, kinds: {} as Record<string, number>, exit: null as number | null, timedOut: false, seconds: 0 };

const note = (body: Record<string, unknown>) =>
  fetch(`${RELAY}/note`, { method: "POST", body: JSON.stringify({ role: "agent", agent: AGENT, ...body }) }).catch(() => {});

/** One or two sentences, no code, short: what a viewer should read next to the sprite. */
function gist(text: string): string | null {
  let t = text
    .split("\n")
    .filter((l) => !/^\s*(\||#|-{3,}|[-*] \S+.*\|)/.test(l)) // tables, headings, rules
    .join(" ")
    .replace(/```[\s\S]*?```/g, " ").replace(/`([^`]*)`/g, "$1").replace(/\*\*/g, "").replace(/\s+/g, " ").trim();
  if (!t || t.length < 4) return null;
  const parts = t.match(/[^.!?]+[.!?]+/g) ?? [t];
  t = parts.slice(0, 2).join(" ").trim();
  if (t.length > 170) t = t.slice(0, 167).replace(/\s+\S*$/, "") + "…";
  return t;
}
let lastThought = "";
let lastThoughtAt = 0;
function thought(text: string | undefined) {
  const g = text && gist(text);
  if (!g || g === lastThought) return;
  lastThought = g;
  lastThoughtAt = Date.now();
  stats.thoughts++;
  note({ type: "thought", text: g });
  console.log(`[${AGENT} ${((Date.now() - t0) / 1000).toFixed(0)}s] ${g}`);
}
function countCall(cmd: string) {
  const m = cmd.match(/nb\.ts\s+(eval|observe|preview|render)/);
  if (!m) return;
  stats.nbCalls++;
  stats.kinds[m[1]] = (stats.kinds[m[1]] ?? 0) + 1;
}

const env = { ...process.env, NB_HTTP: HTTP, NB_AGENT: AGENT };
let child;
if (AGENT === "claude-code") {
  child = spawn(
    "claude",
    [
      "-p",
      prompt,
      "--output-format",
      "stream-json",
      "--verbose",
      "--no-session-persistence",
      "--allowedTools",
      "Bash(node live/bin/nb.ts:*)",
      "Bash(bun live/bin/nb.ts:*)",
      "Bash(sleep:*)",
      "Read",
    ],
    { cwd: ROOT, env, stdio: ["ignore", "pipe", "pipe"] },
  );
} else {
  child = spawn(
    "codex",
    [
      "exec",
      "--json",
      "--ephemeral",
      "--skip-git-repo-check",
      "-s",
      "workspace-write",
      "-c",
      "sandbox_workspace_write.network_access=true",
      "-c",
      'approval_policy="never"',
      "-C",
      ROOT,
      prompt,
    ],
    { cwd: ROOT, env, stdio: ["ignore", "pipe", "pipe"] },
  );
}
note({ type: "task", text: task });

const killer = setTimeout(() => {
  stats.timedOut = true;
  console.log(`[${AGENT}] time limit (${MINUTES} min): stopping`);
  child.kill("SIGTERM");
  setTimeout(() => child.kill("SIGKILL"), 5000);
}, MINUTES * 60_000);

createInterface({ input: child.stdout! }).on("line", (line) => {
  raw.write(line + "\n");
  let ev: any;
  try {
    ev = JSON.parse(line);
  } catch {
    return;
  }
  if (AGENT === "claude-code") {
    if (ev.type === "assistant") {
      const blocks = ev.message?.content ?? [];
      const hasText = blocks.some((b: any) => b.type === "text" && b.text?.trim());
      for (const b of blocks) {
        if (b.type === "text") thought(b.text);
        if (b.type === "tool_use" && b.name === "Bash") {
          countCall(String(b.input?.command ?? ""));
          // Its own words come first; the tool's description only when it said nothing just before.
          if (!hasText && b.input?.description && Date.now() - lastThoughtAt > 2500) thought(b.input.description);
        }
      }
    } else if (ev.type === "user") {
      for (const b of ev.message?.content ?? []) {
        const s = typeof b.content === "string" ? b.content : JSON.stringify(b.content ?? "");
        if (b.type === "tool_result" && /^ERROR|"ERROR/.test(s)) stats.nbErrors++;
      }
    }
  } else {
    const it = ev.item;
    if (ev.type === "item.completed" && it) {
      if (it.type === "agent_message") thought(it.text);
      else if (it.type === "reasoning") thought(it.text ?? it.summary);
      else if (it.type === "command_execution") {
        countCall(String(it.command ?? ""));
        if (/ERROR/.test(String(it.aggregated_output ?? ""))) stats.nbErrors++;
      }
    }
  }
});
createInterface({ input: child.stderr! }).on("line", (l) => raw.write(JSON.stringify({ stderr: l }) + "\n"));

child.on("exit", (code) => {
  clearTimeout(killer);
  stats.exit = code;
  stats.seconds = Math.round((Date.now() - t0) / 1000);
  writeFileSync(join(OUT, `${AGENT}-${stamp}.summary.json`), JSON.stringify(stats, null, 2));
  (DONE ? note({ type: "done", text: "Done." }) : Promise.resolve()).then(() => {
    console.log(JSON.stringify(stats));
    process.exit(0);
  });
});
