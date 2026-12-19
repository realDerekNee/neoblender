# NeoBlender live (exploration)

Watch an agent build a scene in the browser, call by call, without changing how the agent works.

```
agent ──CLI / MCP / HTTP──▶ neoblender ──(NEOBLENDER_LIVE)──▶ relay ──WebSocket──▶ browsers (three.js)
                                 tool answers unchanged        localhost      scene rebuilt from frames
```

## Engine tap

`crates/neoblender-cli/src/live.rs` is off unless `NEOBLENDER_LIVE=http://127.0.0.1:7788` is set.

- **Frames:** each call becomes one frame. It carries:
  - the tool, its arguments, the result text (head and tail kept, so `expect()` results survive) and timings;
  - the scene's objects: world matrices, materials (PBR fields, anisotropy, procedural texture), lights and camera;
  - only the meshes not sent before, keyed by a content hash.
- **Delivery:** frames leave from a background thread through a bounded queue. When it is full, frames are dropped, never waited on. Cost per call: 0.02–0.09 ms.

## Relay

`relay.ts` (Bun) accepts:
- `POST /ingest` from the engine;
- `POST /note` for the agent's thoughts, sent by its harness;
- `/ws` for browsers.

Late viewers get the session so far. Options:
- `DELAY_MS`: emulate a distant viewer.
- `RECORD=`: write a replayable recording.
- `NB_HTTP=`: forward viewers' DSL lines to a `neoblender serve` worker.

## Browser

The stage is `client/theatre.ts`. It rebuilds each frame in three.js and performs every part in, in four stages:
1. a point cloud on the part's surface converges;
2. its edges draw in;
3. the solid scans in behind a lit edge, starting as clay;
4. the material lands, and light falls on it.

The stage also:
- animates size changes from the old size, with a live dimension;
- slides moved parts from where they were;
- lights the part of an object that fails a clearance `expect()`, then shows the fix;
- moves the camera on springs: it pushes in on what the agent works on, then pulls back;
- renders the finish with PCF soft shadows, a softbox environment, GTAO, depth of field focused on the agent's attention, and bloom.

Looks (`Look`) set each design direction's light, materials of the performance, framing and colours.

- **Wiring:** `client/director.ts` handles the source (live relay or recording), turns `expect()` / lint results into checks, and does time travel and stills.
- **Directions:** `directions/darkroom`, `directions/drawing` and `directions/assembly` are this round's three. `stage`, `studio` and `film` are round one; `poc/` is the technical view with a latency table.

## Run

```bash
cargo build --release -p neoblender-cli --bin neoblender      # repo root
cd live && bun install && bun build.ts
bun relay.ts                                                 # http://127.0.0.1:7788
bun agent-sim.ts --scene watch                               # scripted agent over real MCP (scenes/watch.ts)
```

Direction pages replay `recordings/watch.nbl` by default. Query parameters:
- `?live=1`: watch the relay instead.
- `?theme=light|dark`
- `?step=N`: hold at step N.
- `?hold=0.6`: freeze that step's performance at 60%, for stills.
- `?speed=1.3`
- `?once=1`

Tools, in `tools/`, all drive a private headless Chrome on port 9871:
- `deliver.ts <dir>`: stills (light, dark, phone), a 30 s video and a contact sheet per direction.
- `record.ts`: the screencast video and contact sheet.
- `latency.ts`: latency runs.
