#!/usr/bin/env node
// nb: work on a SHARED NeoBlender session (one `neoblender serve` HTTP worker) from any agent's shell.
// Several agents can't share one MCP stdio process; they can share this worker. Every request says who
// sent it ($NB_AGENT), so the live view knows whose call it was. Runs under node (≥23) or bun.
//
//   nb eval [file|-] [--reset]      DSL from a file or stdin; adds to the shared scene (all or nothing)
//   nb observe [part]               the scene now: every object, or one, with sizes in mm
//   nb preview <out.png> [view]     a fast studio picture (quad|cam|front|right|top|iso) to look at
//   nb render <out.png> [-W 1920] [-H 1080] [-s 128]   path-traced still
//
// Env: NB_HTTP (default http://127.0.0.1:8765), NB_AGENT (e.g. claude-code, codex).
import { readFileSync, writeFileSync } from "node:fs";

const HTTP = (process.env.NB_HTTP ?? "http://127.0.0.1:8765").replace(/\/$/, "");
const AGENT = process.env.NB_AGENT ?? "agent";
const [cmd, ...rest] = process.argv.slice(2);
const flag = (k: string, d: string) => {
  const i = rest.indexOf(k);
  return i >= 0 ? rest[i + 1] : d;
};
const mm = (v: number) => (v * 1000).toFixed(v * 1000 < 10 ? 2 : 1);
const vec = (a: number[]) => `(${a.map(mm).join(", ")})`;

type Obj = { id: string; mat: string; pos: number[]; size: number[]; tris: number; wt: boolean };
function line(o: Obj, sign = " ") {
  return `${sign} ${o.id} [${o.mat}${o.wt ? "" : ", NOT watertight"}] size=${vec(o.size)} mm at=${vec(o.pos)} mm tris=${o.tris}`;
}

async function post(path: string, body: Record<string, unknown>) {
  const r = await fetch(`${HTTP}${path}`, { method: "POST", body: JSON.stringify({ ...body, agent: AGENT }) });
  return r;
}

async function main() {
  if (cmd === "eval") {
    const src = rest[0] && rest[0] !== "-" && !rest[0].startsWith("--") ? readFileSync(rest[0], "utf8") : readFileSync(0, "utf8");
    const r = await post("/eval", { code: src, reset: rest.includes("--reset") });
    const j: any = await r.json();
    if (!j.ok) {
      console.log(`ERROR: ${j.error}\nSCENE UNCHANGED: nothing from this call was applied; fix and resend the whole snippet.`);
      process.exit(1);
    }
    const d = j.diff ?? {};
    const objs: Record<string, Obj> = j.summary?.objects ?? {};
    console.log(`OK +${d.added?.length ?? 0} ~${d.modified?.length ?? 0} -${d.removed?.length ?? 0} (scene: ${j.summary?.object_count} objects, ${j.summary?.total_tris} tris)`);
    for (const id of d.added ?? []) if (objs[id]) console.log(line(objs[id], "+"));
    for (const id of d.modified ?? []) if (objs[id]) console.log(line(objs[id], "~"));
    for (const id of d.removed ?? []) console.log(`- ${id}`);
    if (j.lint_text) console.log(`LINT:\n${j.lint_text}`);
    if (j.expect_text) console.log(j.expect_text);
    for (const w of j.warnings ?? []) console.log(`WARN: ${w}`);
  } else if (cmd === "observe") {
    const j: any = await (await fetch(`${HTTP}/observe`)).json();
    const objs: Obj[] = Object.values(j.objects ?? {});
    const want = rest[0];
    console.log(`scene: ${j.object_count} objects, ${j.total_tris} tris, bounds ${vec(j.bounds_min)}..${vec(j.bounds_max)} mm`);
    for (const o of objs) if (!want || o.id === want || o.id.startsWith(want)) console.log(line(o));
  } else if (cmd === "preview" || cmd === "render") {
    const out = rest[0];
    if (!out) throw new Error(`usage: nb ${cmd} <out.png>`);
    const body =
      cmd === "render"
        ? { mode: "pathtrace", width: +flag("-W", "1920"), height: +flag("-H", "1080"), samples: +flag("-s", "128") }
        : { mode: rest[1] && !rest[1].startsWith("-") ? rest[1] : "quad", width: 768, height: 768 };
    const t = performance.now();
    const r = await post("/render", body);
    if (!r.ok || !(r.headers.get("content-type") ?? "").includes("png")) {
      console.log(`ERROR: ${await r.text()}`);
      process.exit(1);
    }
    writeFileSync(out, Buffer.from(await r.arrayBuffer()));
    console.log(`${cmd.toUpperCase()} ${out} ${body.width}x${body.height}${cmd === "render" ? ` ${(body as any).samples} spp` : ` ${(body as any).mode}`} in ${(performance.now() - t).toFixed(0)} ms`);
  } else {
    console.log(readFileSync(new URL(import.meta.url), "utf8").split("\n").slice(1, 11).join("\n").replace(/^\/\/ ?/gm, ""));
    process.exit(cmd ? 1 : 0);
  }
}
main().catch((e) => {
  console.log(`ERROR: ${e instanceof Error ? e.message : e} (is the worker running at ${HTTP}?)`);
  process.exit(1);
});
