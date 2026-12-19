// A viewer of a hosted room (?room=<id>[&roomHost=host:port]): the same frames as a local relay, from the
// room that fans an agent session out to everyone. Frames are decoded in arrival order (decode may be async)
// and handed to the same pipeline. Late-join cost is measured: how long and how many bytes until the scene
// as it stands is on screen (window.__roomJoin).
import { decode, type Frame } from "./live";

export type RoomJoin = { openAt: number; historyEndAt?: number; paintedAt?: number; frames: number; bytes: number; historyFrames?: number; historyBytes?: number };

export function connectRoom(id: string, host: string, onFrame: (f: Frame) => void, onState?: (s: "open" | "closed") => void) {
  let ws: WebSocket;
  let closed = false;
  let queue: Promise<void> = Promise.resolve();
  const joins: RoomJoin[] = ((globalThis as any).__roomJoins = (globalThis as any).__roomJoins ?? []);
  // A room on another host (?roomHost=neoblender.flowith.io from a local page) is still behind TLS.
  const proto = location.protocol === "https:" || !/^(localhost|127\.|\[::1\])/.test(host) ? "wss" : "ws";
  const open = () => {
    const join: RoomJoin = { openAt: performance.now(), frames: 0, bytes: 0 };
    let inHistory = true;
    ws = new WebSocket(`${proto}://${host}/rooms/${encodeURIComponent(id)}/ws`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      join.openAt = performance.now();
      joins.push(join);
      (globalThis as any).__roomJoin = join;
      onState?.("open");
    };
    ws.onmessage = (e) => {
      const buf = e.data as ArrayBuffer;
      if (inHistory) {
        join.frames++;
        join.bytes += buf.byteLength;
        // The room marks the end of the history it sent; after that frames are live.
        const h = peek(buf);
        if (h?.type === "status" && h.text === "history-end") {
          inHistory = false;
          join.historyFrames = h.frames;
          join.historyBytes = h.bytes;
          queue = queue.then(() => {
            join.historyEndAt = performance.now();
            requestAnimationFrame(() => requestAnimationFrame(() => (join.paintedAt = performance.now())));
          });
          return;
        }
      }
      const tRecv = performance.timeOrigin + performance.now();
      queue = queue.then(async () => onFrame(await (decode as (b: ArrayBuffer, t?: number) => Frame | Promise<Frame>)(buf, tRecv)));
    };
    ws.onclose = () => {
      onState?.("closed");
      if (!closed) setTimeout(open, 800);
    };
  };
  open();
  return {
    send: (msg: unknown) => ws?.readyState === 1 && ws.send(JSON.stringify(msg)),
    close() {
      closed = true;
      ws?.close();
    },
  };
}

const td = new TextDecoder();
function peek(buf: ArrayBuffer): any {
  try {
    const hl = new DataView(buf).getUint32(12, true);
    return JSON.parse(td.decode(new Uint8Array(buf, 16, Math.min(hl, 512))));
  } catch {
    return null;
  }
}
