// neoblender.flowith.io: the live view, the two replays, and hosted rooms (one per agent session).
//
//   /            the scripted two-agent build (replay)
//   /real        the real Claude Code + Codex build, as a time-lapse
//   /r/<id>      a live room: anyone with the link can watch; nobody can type into it
//   POST /rooms  a new room → { id, view, up }; rate-limited per IP, and once the ROOM_CREATE_KEY secret is set,
//                needs `Authorization: Bearer <it>` (our relays hold it). `up` (with the room's own key) is for
//                that relay only.
//
//   agent's computer:  neoblender ──localhost──▶ relay ──one WebSocket (up, with key)──▶ Room ──▶ every viewer
//                      neoblender (NEOBLENDER_LIVE=share) ──HTTPS POST /rooms/<id>/ingest (key)──▶ Room
//
// A room keeps the session since its last reset in memory (meshes travel once, so that history is the compact
// form of the scene) and fans live frames out. A viewer that joins late gets a reset, the history, a
// "history-end" marker, then live frames. Frames pass through as opaque bytes.

export interface Env {
  ASSETS: Fetcher;
  ROOM: DurableObjectNamespace;
  ROOM_LIMIT: { limit(o: { key: string }): Promise<{ success: boolean }> };
  GATE: DurableObjectNamespace;
  ROOM_CREATE_KEY?: string; // `wrangler secret put ROOM_CREATE_KEY`
}

/** Equal without leaking where they differ (both hashed first, so lengths never matter). */
async function same(a: string, b: string) {
  const h = async (x: string) => crypto.subtle.digest("SHA-256", new TextEncoder().encode(x));
  const [x, y] = await Promise.all([h(a), h(b)]);
  return (crypto.subtle as SubtleCrypto & { timingSafeEqual(a: ArrayBuffer, b: ArrayBuffer): boolean }).timingSafeEqual(x, y);
}

const ID = /^[A-Za-z0-9]{12,40}$/;
const MAX_FRAME = 30 * 1024 * 1024; // one engine frame (WebSocket messages may be 32 MiB; the engine splits big calls)
const MEM_HISTORY = 48 * 1024 * 1024; // the start of the session kept in memory (a Durable Object has 128 MB)
const STORE_HISTORY = 384 * 1024 * 1024; // all a room keeps; beyond this, only those watching live see the rest
const PACE = 4 * 1024 * 1024; // a late joiner gets stored history in slices this size, a beat apart
const ROW = 1_900_000; // stored frames are cut into rows under SQLite's 2 MB limit
const KEEP = 30 * 24 * 3600_000; // a room (link and session) is deleted 30 days after its last frame

const token = (n: number) => {
  const abc = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789";
  const b = crypto.getRandomValues(new Uint8Array(n));
  return [...b].map((x) => abc[x % abc.length]).join("");
};

export default {
  async fetch(req: Request, env: Env): Promise<Response> {
    const url = new URL(req.url);
    const p = url.pathname;
    if (p === "/real" || p === "/real/") return Response.redirect(`${url.origin}/?rec=/recordings/real.nbl&lapse=1`, 302);
    if (p === "/rooms" && req.method === "POST") {
      // Only our relays open rooms: a per-IP limit first (it also slows guessing), then the shared key.
      const ip = req.headers.get("CF-Connecting-IP") ?? "unknown";
      if (!(await env.ROOM_LIMIT.limit({ key: ip })).success) return new Response("too many rooms, try again in a minute", { status: 429 });
      // The edge limiter above is loose (counted per location); these are exact: per IP, and for the whole site.
      for (const [name, max, ms] of [[`ip:${ip}`, 10, 10 * 60_000], ["all", 300, 24 * 3600_000]] as const) {
        const g = (await (await env.GATE.get(env.GATE.idFromName(name)).fetch("https://gate/", { method: "POST", body: JSON.stringify({ max, ms }) })).json()) as { ok: boolean; retry: number };
        if (!g.ok) return new Response(`too many rooms, try again in ${g.retry} s`, { status: 429, headers: { "Retry-After": String(g.retry) } });
      }
      // Once the share key is set (`wrangler secret put ROOM_CREATE_KEY`), opening a room requires it.
      if (env.ROOM_CREATE_KEY) {
        const given = (req.headers.get("Authorization") ?? "").replace(/^Bearer\s+/i, "");
        if (!given || !(await same(given, env.ROOM_CREATE_KEY))) return new Response("opening a room needs the share key", { status: 401 });
      }
      const id = token(16), key = token(32);
      const r = await env.ROOM.get(env.ROOM.idFromName(id)).fetch("https://room/init", { method: "POST", body: key });
      if (!r.ok) return new Response("could not open a room", { status: 500 });
      const wss = url.origin.replace(/^http/, "ws");
      return Response.json({ id, view: `${url.origin}/r/${id}`, up: `${wss}/rooms/${id}/up?key=${key}`, ingest: `${url.origin}/rooms/${id}/ingest?key=${key}` });
    }
    const m = /^\/rooms\/([^/]+)\/(up|ws|ingest)$/.exec(p);
    if (m) {
      if (!ID.test(m[1])) return new Response("no such room", { status: 404 });
      // The engine itself (NEOBLENDER_LIVE=share) posts batches of frames instead of holding a WebSocket.
      if (m[2] === "ingest") return req.method === "POST" ? env.ROOM.get(env.ROOM.idFromName(m[1])).fetch(req) : new Response("POST frames here", { status: 405 });
      if (req.headers.get("Upgrade") !== "websocket") return new Response("expected a WebSocket", { status: 426 });
      return env.ROOM.get(env.ROOM.idFromName(m[1])).fetch(req);
    }
    // A room's page is the viewer itself (it reads the id from the path).
    if (/^\/r\/[A-Za-z0-9]{12,40}\/?$/.test(p)) return env.ASSETS.fetch(new Request(`${url.origin}/`, req));
    return env.ASSETS.fetch(req);
  },
};

export class Room {
  history: ArrayBuffer[] = []; // the first MEM_HISTORY of the session (all of it, unless it is bigger)
  bytes = 0; // in memory
  stored = 0; // in storage (all of the session up to STORE_HISTORY)
  spilled = false; // frames beyond memory: late joiners read them from storage
  truncated = false; // the session outgrew STORE_HISTORY: later frames reached only live viewers
  joining = new Map<WebSocket, ArrayBuffer[]>(); // viewers still receiving history, and live frames held for them
  up: WebSocket | null = null;
  viewers = new Set<WebSocket>();
  next = 0; // the next frame's number in storage
  alarmAt = 0;

  // The session also lives in the room's own storage (SQLite), so it outlasts the object being evicted from
  // memory: an agent that pauses with nobody watching, or a link opened after the agent has finished.
  constructor(private state: DurableObjectState) {
    state.blockConcurrencyWhile(async () => this.load());
  }

  async fetch(req: Request): Promise<Response> {
    const url = new URL(req.url);
    if (url.pathname === "/init") {
      await this.state.storage.put("key", await req.text());
      this.keep();
      return new Response("ok");
    }
    const key = (await this.state.storage.get<string>("key")) ?? null;
    if (!key) return new Response("no such room", { status: 404 });
    if (url.pathname.endsWith("/ingest")) {
      // A batch from the engine: repeated u32 LE length + frame. Each is stamped here, as the relay stamps.
      if (url.searchParams.get("key") !== key) return new Response("not the room's agent", { status: 403 });
      const body = new Uint8Array(await req.arrayBuffer());
      const dv = new DataView(body.buffer, body.byteOffset, body.byteLength);
      for (let o = 0; o + 4 <= body.byteLength; ) {
        const n = dv.getUint32(o, true);
        if (n === 0 || o + 4 + n > body.byteLength) break;
        const framed = new Uint8Array(8 + n);
        new DataView(framed.buffer).setFloat64(0, Date.now(), true);
        framed.set(body.subarray(o + 4, o + 4 + n), 8);
        await this.ingest(framed.buffer);
        o += 4 + n;
      }
      // Tell the engine (it prints it for the user) once the room can no longer keep everything.
      return this.truncated ? Response.json({ notice: FULL }) : new Response(null, { status: 204 });
    }
    const pair = new WebSocketPair();
    const [client, server] = Object.values(pair);
    server.accept();
    // Newer runtimes hand binary messages over as Blobs unless asked otherwise; the room counts bytes.
    (server as WebSocket & { binaryType: string }).binaryType = "arraybuffer";
    if (url.pathname.endsWith("/up")) {
      if (url.searchParams.get("key") !== key) return new Response("not the room's agent", { status: 403 });
      this.up?.close(4000, "replaced");
      this.up = server;
      server.addEventListener("message", (e) => this.ingest(e.data));
      server.addEventListener("close", () => this.up === server && (this.up = null));
    } else {
      // Viewers watch; anything they send is ignored.
      this.admit(server);
      server.addEventListener("close", () => (this.viewers.delete(server), this.joining.delete(server)));
      server.addEventListener("error", () => (this.viewers.delete(server), this.joining.delete(server)));
    }
    return new Response(null, { status: 101, webSocket: client });
  }

  private async ingest(raw: string | ArrayBuffer | ArrayBufferView | Blob) {
    if (typeof raw === "string") {
      // The relay (re)connected: it resends everything, so start over.
      if (/"op"\s*:\s*"resync"/.test(raw)) this.clear();
      return;
    }
    const data: ArrayBuffer =
      raw instanceof ArrayBuffer ? raw : ArrayBuffer.isView(raw) ? (raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength) as ArrayBuffer) : await raw.arrayBuffer();
    if (data.byteLength > MAX_FRAME) return;
    if ((await kindOf(data)) === "reset") this.clear();
    if (this.stored + data.byteLength <= STORE_HISTORY) {
      this.store(data);
      if (!this.spilled && this.bytes + data.byteLength <= MEM_HISTORY) {
        this.history.push(data);
        this.bytes += data.byteLength;
      } else this.spilled = true;
    } else if (!this.truncated) {
      this.truncated = true;
      await this.state.storage.put("truncated", true);
      const n = status("history-truncated", { kept: this.stored });
      for (const v of this.viewers) send(v, n);
    }
    for (const v of this.viewers) send(v, data);
    for (const q of this.joining.values()) q.push(data);
  }

  private clear() {
    this.history = [];
    this.bytes = 0;
    this.stored = 0;
    this.spilled = false;
    this.truncated = false;
    this.state.storage.sql.exec("DELETE FROM frames");
    this.state.storage.delete("truncated");
  }

  private async load() {
    const sql = this.state.storage.sql;
    sql.exec("CREATE TABLE IF NOT EXISTS frames (n INTEGER NOT NULL, part INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY (n, part))");
    this.truncated = !!(await this.state.storage.get("truncated"));
    this.stored = Number([...sql.exec("SELECT COALESCE(SUM(length(data)), 0) AS b FROM frames")][0].b);
    this.next = Number([...sql.exec("SELECT COALESCE(MAX(n), -1) AS n FROM frames")][0].n) + 1;
    // The start of the session back into memory; the rest stays in storage for late joiners.
    for (const f of this.frames(0, this.next)) {
      if (this.bytes + f.byteLength > MEM_HISTORY) {
        this.spilled = true;
        break;
      }
      this.history.push(f);
      this.bytes += f.byteLength;
    }
  }

  /** Stored frames from..to-1, joined from their row pieces, in order. */
  private *frames(from: number, to: number): Generator<ArrayBuffer> {
    let n = -1;
    let parts: Uint8Array[] = [];
    const join = () => {
      const m = new Uint8Array(parts.reduce((a, p) => a + p.byteLength, 0));
      parts.reduce((o, p) => (m.set(p, o), o + p.byteLength), 0);
      return m.buffer;
    };
    for (const row of this.state.storage.sql.exec("SELECT n, part, data FROM frames WHERE n >= ? AND n < ? ORDER BY n, part", from, to)) {
      if (row.n !== n) {
        if (n >= 0) yield join();
        n = row.n as number;
        parts = [];
      }
      parts.push(new Uint8Array(row.data as ArrayBuffer));
    }
    if (n >= 0) yield join();
  }

  /** One frame into storage, in pieces under SQLite's 2 MB row limit. */
  private store(data: ArrayBuffer) {
    const n = this.next++;
    this.stored += data.byteLength;
    for (let o = 0, part = 0; o < data.byteLength; o += ROW, part++) {
      this.state.storage.sql.exec("INSERT INTO frames (n, part, data) VALUES (?, ?, ?)", n, part, data.slice(o, o + ROW));
    }
    this.keep();
  }

  /** A room (its link and session) is deleted KEEP after its last frame. */
  private keep() {
    const now = Date.now();
    if (now - this.alarmAt < 3600_000) return;
    this.alarmAt = now;
    this.state.storage.setAlarm(now + KEEP);
  }

  async alarm() {
    for (const v of this.viewers) v.close(4004, "this room has expired");
    this.up?.close(4004, "this room has expired");
    this.history = [];
    this.bytes = 0;
    this.stored = 0;
    this.spilled = false;
    await this.state.storage.deleteAll();
  }

  private async admit(ws: WebSocket) {
    send(ws, note({ v: 1, kind: "reset", synthetic: true, t_emit: Date.now() }));
    if (!this.spilled) {
      for (const m of this.history) send(ws, m);
      this.done(ws, this.history.length, this.bytes);
      this.viewers.add(ws);
      return;
    }
    // A big session: read it from storage and send it in slices, a beat apart, so neither this object's memory
    // nor the connection is flooded. Frames that arrive meanwhile wait for this viewer, then follow in order.
    this.joining.set(ws, []);
    const upto = this.next;
    let frames = 0, bytes = 0, slice = 0;
    for (const f of this.frames(0, upto)) {
      if (!this.joining.has(ws)) return; // gone
      send(ws, f);
      frames++;
      bytes += f.byteLength;
      slice += f.byteLength;
      if (slice >= PACE) {
        slice = 0;
        await new Promise((r) => setTimeout(r, 120));
      }
    }
    const held = this.joining.get(ws) ?? [];
    this.joining.delete(ws);
    for (const m of held) send(ws, m);
    this.done(ws, frames + held.length, bytes);
    this.viewers.add(ws);
  }

  private done(ws: WebSocket, frames: number, bytes: number) {
    if (this.truncated) send(ws, status("history-truncated", { kept: this.stored }));
    send(ws, status("history-end", { frames, bytes }));
  }
}

const send = (ws: WebSocket, m: ArrayBuffer) => {
  try {
    ws.send(m);
  } catch {
    /* a viewer that went away */
  }
};

const FULL =
  "this room keeps the first 384 MB of the session; later steps reach only people watching live. " +
  "For the whole build, watch on this computer through a local relay (live/relay.ts) or share an export (.glb).";
const status = (text: string, extra: Record<string, unknown>) => note({ v: 1, kind: "note", type: "status", text, ...extra, t_emit: Date.now() });

const enc = new TextEncoder();
const dec = new TextDecoder();

/** A frame with no scene, laid out like the engine's and stamped like the relay stamps (f64 ms, then NBL1). */
function note(header: Record<string, unknown>): ArrayBuffer {
  const hj = enc.encode(JSON.stringify(header));
  const pad = (4 - ((8 + hj.length) % 4)) % 4;
  const out = new Uint8Array(8 + 8 + hj.length + pad);
  const dv = new DataView(out.buffer);
  dv.setFloat64(0, Date.now(), true);
  out.set(enc.encode("NBL1"), 8);
  dv.setUint32(12, hj.length + pad, true);
  out.set(hj, 16);
  out.fill(32, 16 + hj.length);
  return out.buffer;
}

/** A frame's kind ("reset", "call", "note"): NBL1 headers are plain JSON, NBL2 raw-deflated. */
async function kindOf(m: ArrayBuffer): Promise<string | undefined> {
  try {
    const dv = new DataView(m);
    const magic = dec.decode(new Uint8Array(m, 8, 4));
    const hl = dv.getUint32(12, true);
    let raw = new Uint8Array(m, 16, hl);
    if (magic === "NBL2") {
      const s = new Blob([raw]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
      raw = new Uint8Array(await new Response(s).arrayBuffer());
    }
    return JSON.parse(dec.decode(raw)).kind;
  } catch {
    return undefined;
  }
}

/** An exact sliding-window counter: { max, ms } → ok, or how many seconds until one more is allowed. */
export class Gate {
  constructor(private state: DurableObjectState) {}
  async fetch(req: Request): Promise<Response> {
    const { max, ms } = (await req.json()) as { max: number; ms: number };
    const now = Date.now();
    const times = ((await this.state.storage.get<number[]>("t")) ?? []).filter((t) => now - t < ms);
    if (times.length >= max) return Response.json({ ok: false, retry: Math.max(1, Math.ceil((ms - (now - times[0])) / 1000)) });
    times.push(now);
    await this.state.storage.put("t", times);
    return Response.json({ ok: true, retry: 0 });
  }
}
