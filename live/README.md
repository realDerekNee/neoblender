# NeoBlender live (exploration)

Watch an agent build a scene in the browser, call by call, without changing how the agent works.

```
agent ──CLI / MCP / HTTP──▶ neoblender ──(NEOBLENDER_LIVE)──▶ relay ──WebSocket──▶ browsers (three.js)
                                 tool answers unchanged        localhost      scene rebuilt from frames
```

- **Engine tap** (`crates/neoblender-cli/src/live.rs`): off unless `NEOBLENDER_LIVE=http://127.0.0.1:7788`.
  - Each call becomes one frame: tool, arguments, result text, timings, the scene's objects (world matrices, materials, lights, camera) and only the meshes not sent before (content hash).
  - Frames go out from a background thread through a bounded queue; they are dropped, never waited on.
  - Cost per call: 0.02–0.09 ms.
- **Relay** (`relay.ts`, Bun): `POST /ingest` from the engine, `POST /note` for the agent's thoughts (from its harness), `/ws` for browsers.
  - Late viewers get the session so far.
  - `DELAY_MS` adds a one-way delay; `RECORD=` writes a replayable recording.
  - `NB_HTTP=` forwards viewers' DSL lines to a `neoblender serve` worker.
- **Client** (`client/`): frame decoding, three.js rebuild, grow-in reveal, time travel, latency probes.
- **Pages**:
  - `poc/`: technical view with a per-call latency table.
  - `directions/stage`, `directions/studio`, `directions/film`: three UI directions.

## Run

```bash
cargo build --release -p neoblender-cli --bin neoblender   # repo root
cd live && bun install && bun build.ts
bun relay.ts                                              # http://127.0.0.1:7788
bun agent-sim.ts                                          # scripted agent over real MCP
```

Open `http://127.0.0.1:7788/poc/` to watch live.

The direction pages replay `recordings/turntable.nbl` by default. Query parameters:
- `?live=1`: watch the relay instead.
- `?theme=light|dark`
- `?step=N`: hold at step N.

Tools:
- `bun tools/latency.ts <label>`: latency run in a private headless Chrome on port 9871.
- `bun tools/shoot.ts <dir>`: stills.

## Frame format

`NBL1` | u32 header length (padded to 4) | header JSON | blobs (positions f32×3, normals f32×3 when `n`, indices u32×3; optional PNG).

The relay prefixes each frame with an f64 relay timestamp.
