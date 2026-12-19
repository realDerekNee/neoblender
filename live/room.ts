// NeoBlender live room: a local stand-in for the hosted room (one per agent session, e.g. a Durable Object).
//
//   agent's computer:  neoblender ──localhost──▶ relay ──one WebSocket (UPSTREAM)──▶ room ──▶ every viewer
//
// The room keeps the session since its last reset (the engine sends each mesh once, so that history is the
// compact form) and fans live frames out. A viewer that joins late gets: a reset, the history, a
// "history-end" marker, then live frames. Frames are the relay's bytes unchanged (f64 relay stamp + NBL1).
//
//   PORT=7790 bun room.ts
//   DELAY_MS=40   one-way delay on both legs (relay→room and room→viewer), to emulate a WAN
//   BW_KBPS=8000  pace each viewer's downlink to this bandwidth
//
//   WS   /rooms/:id/up      the relay's persistent upstream (binary frames; text {"op":"resync"} first)
//   POST /rooms/:id/ingest  fallback: one NBL1 frame (stamped here) or a stamped frame
//   WS   /rooms/:id/ws      viewers; their text messages (edits) go up to the relay
//   GET  /rooms, /rooms/:id/log, /health; anything else: the same static files as the relay
import { existsSync, readFileSync, statSync } from "node:fs";
import { extname, join, normalize } from "node:path";
import { inflateRawSync } from "node:zlib";
import type { ServerWebSocket } from "bun";

const PORT = Number(process.env.PORT ?? 7790);
const DELAY = Number(process.env.DELAY_MS ?? 0);
const BW = Number(process.env.BW_KBPS ?? 0);
const ROOT = import.meta.dir;
const enc = new TextEncoder();
const dec = new TextDecoder();

type Viewer = { ws: ServerWebSocket<Sock>; free: number; joined: number; historyBytes: number; historyFrames: number };
type Sock = { room: string; kind: "up" | "viewer"; viewer?: Viewer };
type Room = {
  id: string;
  history: Uint8Array[];
  bytes: number; // history bytes
  total: number; // everything ever ingested
  viewers: Set<Viewer>;
  up: ServerWebSocket<Sock> | null;
  log: { seq?: number; kind: string; size: number; tRelay: number; tRoom: number }[];
  joins: { at: number; historyFrames: number; historyBytes: number }[];
};
const rooms = new Map<string, Room>();
const room = (id: string) => {
  let r = rooms.get(id);
  if (!r) {
    r = { id, history: [], bytes: 0, total: 0, viewers: new Set(), up: null, log: [], joins: [] };
    rooms.set(id, r);
  }
  return r;
};

/** A frame that carries no scene (same layout as the engine's), stamped like the relay stamps. */
function jsonMsg(header: Record<string, unknown>): Uint8Array {
  const hj = enc.encode(JSON.stringify(header));
  const pad = (4 - ((8 + hj.length) % 4)) % 4;
  const out = new Uint8Array(8 + 8 + hj.length + pad);
  const dv = new DataView(out.buffer);
  dv.setFloat64(0, Date.now(), true);
  out.set(enc.encode("NBL1"), 8);
  dv.setUint32(12, hj.length + pad, true);
  out.set(hj, 16);
  out.fill(32, 16 + hj.length);
  return out;
}
/** The frame's header (kind, seq) without touching the bytes sent on: NBL1 plain JSON, NBL2 raw-deflated JSON. */
const headerOf = (m: Uint8Array) => {
  try {
    const dv = new DataView(m.buffer, m.byteOffset, m.byteLength);
    const magic = dec.decode(m.subarray(8, 12));
    const hl = dv.getUint32(12, true);
    const raw = m.subarray(16, 16 + hl);
    return JSON.parse(dec.decode(magic === "NBL2" ? inflateRawSync(raw) : raw));
  } catch {
    return {};
  }
};

/** Send to one viewer: down-leg delay, then paced to the bandwidth (order kept). */
function deliver(v: Viewer, m: Uint8Array) {
  const now = Date.now();
  let at = now + DELAY;
  if (BW > 0) {
    at = Math.max(at, v.free);
    v.free = at + (m.byteLength * 8) / BW; // kbps = bits per ms
  }
  const go = () => v.ws.readyState === 1 && v.ws.send(m);
  at > now ? setTimeout(go, at - now) : go();
}

function ingest(r: Room, m: Uint8Array) {
  const h = headerOf(m);
  if (h.kind === "reset") {
    r.history = [];
    r.bytes = 0;
  }
  r.history.push(m);
  r.bytes += m.byteLength;
  r.total += m.byteLength;
  r.log.push({ seq: h.seq, kind: h.kind, size: m.byteLength, tRelay: new DataView(m.buffer, m.byteOffset, 8).getFloat64(0, true), tRoom: Date.now() });
  if (r.log.length > 5000) r.log.shift();
  for (const v of r.viewers) deliver(v, m);
}

/** A viewer (re)joins: a clean start, the session so far, a marker, then live frames. */
function admit(r: Room, ws: ServerWebSocket<Sock>) {
  const v: Viewer = { ws, free: 0, joined: Date.now(), historyBytes: r.bytes, historyFrames: r.history.length };
  ws.data.viewer = v;
  deliver(v, jsonMsg({ v: 1, kind: "reset", synthetic: true, t_emit: Date.now() }));
  for (const m of r.history) deliver(v, m);
  deliver(v, jsonMsg({ v: 1, kind: "note", type: "status", text: "history-end", frames: r.history.length, bytes: r.bytes, t_emit: Date.now() }));
  r.viewers.add(v);
  r.joins.push({ at: v.joined, historyFrames: v.historyFrames, historyBytes: v.historyBytes });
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

Bun.serve<Sock, {}>({
  port: PORT,
  hostname: "127.0.0.1",
  async fetch(req, server) {
    const url = new URL(req.url);
    const m = url.pathname.match(/^\/rooms\/([\w-]+)\/(up|ws|ingest|log)$/);
    if (m) {
      const [, id, what] = m;
      if (what === "up" || what === "ws") {
        return server.upgrade(req, { data: { room: id, kind: what === "up" ? "up" : "viewer" } }) ? undefined : new Response("upgrade failed", { status: 400 });
      }
      if (what === "ingest" && req.method === "POST") {
        let b = new Uint8Array(await req.arrayBuffer());
        if (/^NBL[12]$/.test(dec.decode(b.subarray(0, 4)))) {
          const s = new Uint8Array(8 + b.byteLength);
          new DataView(s.buffer).setFloat64(0, Date.now(), true);
          s.set(b, 8);
          b = s;
        }
        const r = room(id);
        DELAY > 0 ? setTimeout(() => ingest(r, b), DELAY) : ingest(r, b);
        return new Response("ok");
      }
      if (what === "log") {
        const r = room(id);
        return Response.json({ log: r.log, joins: r.joins });
      }
    }
    if (url.pathname === "/rooms") {
      return Response.json(
        [...rooms.values()].map((r) => ({ id: r.id, frames: r.history.length, bytes: r.bytes, total: r.total, viewers: r.viewers.size, up: !!r.up })),
      );
    }
    if (url.pathname === "/health") return Response.json({ ok: true, rooms: rooms.size, delay: DELAY, bwKbps: BW });
    let path = normalize(decodeURIComponent(url.pathname)).replace(/^(\.\.[/\\])+/, "");
    if (path.endsWith("/")) path += "index.html";
    const file = join(ROOT, path);
    if (!file.startsWith(ROOT) || !existsSync(file) || statSync(file).isDirectory()) return new Response("not found", { status: 404 });
    return new Response(readFileSync(file), {
      headers: { "content-type": TYPES[extname(file)] ?? "application/octet-stream", "cache-control": "no-store" },
    });
  },
  websocket: {
    maxPayloadLength: 64 * 1024 * 1024,
    open(ws) {
      const r = room(ws.data.room);
      if (ws.data.kind === "up") r.up = ws;
      else admit(r, ws);
    },
    close(ws) {
      const r = room(ws.data.room);
      if (ws.data.kind === "up") {
        if (r.up === ws) r.up = null;
      } else if (ws.data.viewer) r.viewers.delete(ws.data.viewer);
    },
    message(ws, raw) {
      const r = room(ws.data.room);
      if (ws.data.kind === "up") {
        if (typeof raw === "string") {
          // The relay (re)connected and is about to send its whole history: start the room over.
          const msg = JSON.parse(raw);
          if (msg.op === "resync") {
            const run = () => {
              r.history = [];
              r.bytes = 0;
              for (const v of r.viewers) deliver(v, jsonMsg({ v: 1, kind: "reset", synthetic: true, t_emit: Date.now() }));
            };
            DELAY > 0 ? setTimeout(run, DELAY) : run();
          }
          return;
        }
        const b = new Uint8Array(raw);
        DELAY > 0 ? setTimeout(() => ingest(r, b), DELAY) : ingest(r, b);
      } else if (typeof raw === "string" && r.up) {
        // A viewer's edit goes up to the agent's relay (which applies it when it has an HTTP worker).
        const up = r.up;
        DELAY > 0 ? setTimeout(() => up.send(raw), DELAY * 2) : up.send(raw);
      }
    },
  },
});
console.log(`room server on http://127.0.0.1:${PORT}  (delay ${DELAY} ms each way${BW ? `, ${BW} kbps per viewer` : ""})`);
