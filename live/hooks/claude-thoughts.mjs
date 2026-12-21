#!/usr/bin/env node
// Claude Code hook (PreToolUse / Stop): post the latest assistant text of an interactive session to the
// NeoBlender live relay as the agent's thought, so viewers see why it is about to call `nb`.
// Not installed anywhere: copy the snippet from hooks/README.md into a project's .claude/settings.json.
// Env: NB_RELAY (default http://127.0.0.1:7788), NB_AGENT (default claude-code).
import { readFileSync } from "node:fs";

const RELAY = process.env.NB_RELAY ?? "http://127.0.0.1:7788";
const AGENT = process.env.NB_AGENT ?? "claude-code";
let input = {};
try {
  input = JSON.parse(readFileSync(0, "utf8"));
} catch {}
const tool = input.tool_name ?? "";
const cmd = String(input.tool_input?.command ?? "");
if (input.hook_event_name === "PreToolUse" && !(tool === "Bash" && /nb\.ts|neoblender/.test(cmd))) process.exit(0);

// The transcript is JSONL; the last assistant message with text is what it just said.
let text = input.tool_input?.description ?? "";
try {
  const lines = readFileSync(input.transcript_path, "utf8").trim().split("\n").reverse();
  for (const l of lines.slice(0, 60)) {
    const e = JSON.parse(l);
    const blocks = e.message?.role === "assistant" ? e.message.content ?? [] : [];
    const t = (Array.isArray(blocks) ? blocks : []).filter((b) => b.type === "text").map((b) => b.text).join(" ").trim();
    if (t) {
      text = t;
      break;
    }
  }
} catch {}
text = text.replace(/```[\s\S]*?```/g, " ").replace(/\s+/g, " ").trim();
const two = (text.match(/[^.!?]+[.!?]+/g) ?? [text]).slice(0, 2).join(" ").slice(0, 170);
if (!two) process.exit(0);
const type = input.hook_event_name === "Stop" ? "done" : "thought";
await fetch(`${RELAY}/note`, { method: "POST", body: JSON.stringify({ role: "agent", type, text: two, agent: AGENT }) }).catch(() => {});
process.exit(0);
