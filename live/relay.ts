// NeoBlender live relay: engine frames in (POST /ingest), browsers out (WebSocket /ws).
//
// Runs next to the agent (same computer as NeoBlender), for watching on this computer: open http://127.0.0.1:7788/.
// To let anyone watch, the engine streams to a room on neoblender.flowith.io by itself (NEOBLENDER_LIVE=share);
// SHARE below does the same through this relay.
//
//   PORT=7788 bun relay.ts                 serve /ws, /ingest, /note, static pages
//   DELAY_MS=60 bun relay.ts               add one-way network delay to every frame (emulate a far viewer)
//   RECORD=recordings/x.nbl bun relay.ts   also append every frame to a recording (replayable offline)
//   NB_HTTP=http://127.0.0.1:8765          forward viewers' own edits to a NeoBlender HTTP worker
//   UPSTREAM=ws://host/rooms/<id>/up       also forward every frame to a room (the hosted fan-out for remote viewers)
//   SHARE=https://neoblender.flowith.io    open a room there and stream to it (prints the link anyone can watch);
//                                          with the share key in NEOBLENDER_SHARE_KEY once the site requires one
import { appendFileSync, existsSync, mkdirSync, readFileSync, statSync } from "node:fs";
import { dirname, extname, join, normalize } from "node:path";
import type { ServerWebSocket } from "bun";

const PORT = Number(process.env.PORT ?? 7788);
const DELAY = Number(process.env.DELAY_MS ?? 0);
const RECORD = process.env.RECORD;
const NB_HTTP = process.env.NB_HTTP;
// SHARE=https://neoblender.flowith.io: open a room there and stream this session to it; prints the link to watch.
let UPSTREAM = process.env.UPSTREAM;
if (process.env.SHARE) {
  // Opening a room takes the share key when the site requires one: NEOBLENDER_SHARE_KEY.
  const shareKey = process.env.NEOBLENDER_SHARE_KEY ?? "";
  const r = await fetch(`${process.env.SHARE.replace(/\/$/, "")}/rooms`, { method: "POST", headers: shareKey ? { Authorization: `Bearer ${shareKey}` } : {} });
  if (!r.ok) throw new Error(`could not open a room: ${r.status} ${await r.text()}`);
  const room = (await r.json()) as { id: string; view: string; up: string };
  UPSTREAM = room.up;
  console.log(`watch: ${room.view}`);
}
const ROOT = import.meta.dir;

const history: Uint8Array[] = [];
const clients = new Set<ServerWebSocket<unknown>>();
const enc = new TextEncoder();

if (RECORD) mkdirSync(dirname(join(ROOT, RECORD)), { recursive: true });

/** Frame for things that carry no scene: thoughts, status, viewers' edits. Same layout as the engine's. */
function jsonFrame(header: Record<string, unknown>): Uint8Array {
  let hj = enc.encode(JSON.stringify(header));
  const pad = (4 - ((8 + hj.length) % 4)) % 4;
  const out = new Uint8Array(8 + hj.length + pad);
  out.set(enc.encode("NBL1"), 0);
  new DataView(out.buffer).setUint32(4, hj.length + pad, true);
  out.set(hj, 8);
  out.fill(32, 8 + hj.length);
  return out;
}

/** Relay envelope: f64 relay time (ms since epoch) + the frame. */
function stamp(frame: Uint8Array): Uint8Array {
  const out = new Uint8Array(8 + frame.length);
  new DataView(out.buffer).setFloat64(0, Date.now(), true);
  out.set(frame, 8);
  return out;
}

function publish(frame: Uint8Array) {
  const msg = stamp(frame);
  history.push(msg);
  if (RECORD) {
    const len = new Uint8Array(4);
    new DataView(len.buffer).setUint32(0, msg.length, true);
    appendFileSync(join(ROOT, RECORD), len);
    appendFileSync(join(ROOT, RECORD), msg);
  }
  const send = () => {
    for (const c of clients) c.send(msg);
  };
  DELAY > 0 ? setTimeout(send, DELAY) : send();
  upstream.send(msg);
}

/**
 * One persistent WebSocket to the room. While it is down nothing is queued: on (re)connect the relay says
 * "resync" and sends its whole history, so the room rebuilds exactly. A stalled link (too much buffered) is
 * closed and resynced rather than allowed to grow.
 */
const upstream = (() => {
  if (!UPSTREAM) return { send(_m: Uint8Array) {} };
  let ws: WebSocket | null = null;
  let backoff = 500;
  const LIMIT = 32 * 1024 * 1024;
  const connect = () => {
    const s = new WebSocket(UPSTREAM);
    s.binaryType = "arraybuffer";
    s.onopen = () => {
      ws = s;
      backoff = 500;
      s.send(JSON.stringify({ op: "resync" }));
      for (const m of history) s.send(m);
      console.log(`upstream open (${history.length} frames resent)`);
    };
    s.onmessage = (e) => viewerEdit(typeof e.data === "string" ? e.data : "");
    s.onclose = () => {
      if (ws === s) ws = null;
      setTimeout(connect, backoff);
      backoff = Math.min(8000, backoff * 2);
    };
    s.onerror = () => {};
  };
  connect();
  return {
    send(m: Uint8Array) {
      if (!ws || ws.readyState !== 1) return;
      if (ws.bufferedAmount > LIMIT) return ws.close(); // resync on reconnect
      ws.send(m);
    },
  };
})();

/** A viewer's own edit (from a local viewer or through the room): one DSL statement for the HTTP worker. */
async function viewerEdit(raw: string) {
  if (!NB_HTTP || !raw) return;
  let msg: { op?: string; code?: unknown };
  try {
    msg = JSON.parse(raw);
  } catch {
    return;
  }
  if (msg.op !== "eval" || typeof msg.code !== "string") return;
  publish(jsonFrame({ v: 1, kind: "note", role: "user", text: msg.code, t_emit: Date.now() }));
  await fetch(`${NB_HTTP}/eval`, { method: "POST", body: JSON.stringify({ code: msg.code, reset: false }) }).catch(() => {});
}

const TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".svg": "image/svg+xml",
  ".nbl": "application/octet-stream",
  ".woff2": "font/woff2",
};

Bun.serve({
  port: PORT,
  hostname: "127.0.0.1",
  async fetch(req, server) {
    const url = new URL(req.url);
    if (url.pathname === "/ws") {
      return server.upgrade(req) ? undefined : new Response("upgrade failed", { status: 400 });
    }
    if (url.pathname === "/ingest" && req.method === "POST") {
      publish(new Uint8Array(await req.arrayBuffer()));
      return new Response("ok");
    }
    if (url.pathname === "/note" && req.method === "POST") {
      const body = await req.json();
      publish(jsonFrame({ v: 1, kind: "note", t_emit: Date.now(), ...body }));
      return new Response("ok");
    }
    if (url.pathname === "/reset" && req.method === "POST") {
      history.length = 0;
      publish(jsonFrame({ v: 1, kind: "reset", t_emit: Date.now() }));
      return new Response("ok");
    }
    if (url.pathname === "/health") return Response.json({ ok: true, frames: history.length, clients: clients.size });
    if (url.pathname === "/") return Response.redirect("/directions/darkroom/?live=1", 302);
    // Static files (pages, bundles, recordings).
    let path = normalize(decodeURIComponent(url.pathname)).replace(/^(\.\.[/\\])+/, "");
    if (path.endsWith("/")) path += "index.html";
    const file = join(ROOT, path);
    if (!file.startsWith(ROOT) || !existsSync(file) || statSync(file).isDirectory()) {
      return new Response("not found", { status: 404 });
    }
    return new Response(readFileSync(file), {
      headers: { "content-type": TYPES[extname(file)] ?? "application/octet-stream", "cache-control": "no-store" },
    });
  },
  websocket: {
    open(ws) {
      clients.add(ws);
      // A late viewer gets the whole session so far, then live frames.
      for (const m of history) ws.send(m);
    },
    close(ws) {
      clients.delete(ws);
    },
    async message(_ws, raw) {
      // A viewer's own edit: one DSL statement, applied to the HTTP worker's session (the agent sees it in
      // its next nb_observe delta). Without NB_HTTP, viewers only watch.
      if (typeof raw === "string") await viewerEdit(raw);
    },
  },
});
console.log(`relay on http://127.0.0.1:${PORT}  (delay ${DELAY} ms${RECORD ? `, recording ${RECORD}` : ""}${UPSTREAM ? `, upstream ${UPSTREAM.replace(/key=[^&]+/, "key=…")}` : ""})`);
