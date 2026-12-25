# NeoBlender live view

Watch an agent build a scene, call by call, in a browser — without changing how the agent works.

```
agent ──CLI / MCP / HTTP──▶ neoblender ──NEOBLENDER_LIVE──▶ a room on neoblender.flowith.io ──▶ anyone with the link
                                 tool answers unchanged      (or a relay on this computer)          (three.js viewer)
```

## Watch an agent

Set one variable for the process that runs NeoBlender, then use it as usual:

```bash
NEOBLENDER_LIVE=share neoblender mcp          # or: serve --port 8765, or: eval scene.nb
```

- It prints `NeoBlender live: anyone with this link can watch: https://neoblender.flowith.io/r/…` on stderr.
- Over MCP the agent also gets the link once, with its first tool answer, and is asked to give it to the user.
- `neoblender serve` reports it in `GET /health` (`"live"`).
- One-shot CLI calls from the same folder reuse their room for 12 hours: one link follows a whole task.
- The agent is named from its harness (Claude Code, Codex) or, over MCP, by the client itself.
- Anyone with the link can watch; nobody can type into a room. Late joiners get the session so far, also after
  the agent has finished: a room keeps its session for 30 days after its last frame, then it is deleted.
- What is sent: each call's tool, arguments, result text, the scene (objects, materials, lights, camera, meshes),
  the pictures the agent was shown and its finished stills (path trace, LightMix, Cycles, EEVEE; also read from the file when
  they are saved). Nothing is sent unless `NEOBLENDER_LIVE` is set.

### Big scenes

- Each call sends only the meshes the room does not have yet. CLI calls remember this per folder too, so a
  long CLI session costs about what an MCP one does.
- Each mesh ID covers all positions, indices, authored normals and the smoothing angle.
  If delivery fails, the next call resends the current geometry. Frame sizes are checked
  after encoding against the room's 30 MiB limit. Large calls split into several frames
  with meshes before the step. An image that does not fit can be omitted.
- A mesh over the sender budget or too large for a frame appears as an outline. The
  page says why, and the engine prints it for the user. A local relay has no such limit.
- A room keeps the first 384 MB of a session (in memory up to 48 MB, the rest streamed from its storage to
  people who join later). Past that, later steps reach only people watching live; the engine and the page say so.
- The viewer keeps big scenes smooth: shadows are redrawn only when something moves; settled parts of one
  material are batched (from 200 parts); quality steps down while frames are slow (no ambient occlusion, then no
  depth of field, then a pixel ratio of 1 and plain glass), and a very heavy scene says so on the page.
  `?quality=0` (to 3) pins the level, for stills and recordings.

To watch only on this computer, run the relay (`bun relay.ts`), set `NEOBLENDER_LIVE=http://127.0.0.1:7788`
and open http://127.0.0.1:7788/.

## Pages on neoblender.flowith.io

| Path | What |
|---|---|
| `/` | a two-agent build (Claude Code and Codex on one session), replayed |
| `/real` | the real Claude Code + Codex build, as a time-lapse (`?lapse=1`) |
| `/r/<id>` | a live room |

Viewer parameters: `?theme=light|dark`, `?rec=<url>` (a recording), `?lapse=1`, `?step=N&hold=0.5` (stop there),
`?speed=2`, `?once=1`.

## Pieces

- `crates/neoblender-cli/src/live.rs` — the engine tap. Off unless `NEOBLENDER_LIVE` is set; frames leave from a
  background thread through a bounded queue and are dropped, never waited on. Frames: `NBL2` (deflated header;
  meshes welded, quantised to 16 bits, deltas as varints, deflated; renders as progressive JPEG). To a room it
  posts batches with the system curl, as `neoblender fetch` does.
- `worker/` — neoblender.flowith.io: the viewer, the two recordings, rooms (Durable Objects; a room's session is
  kept in its SQLite storage). Opening a room is rate-limited (10 per IP per 10 minutes, 300 a day). Deploy:
  `bun build.ts && npx wrangler deploy` in `worker/`.
- `relay.ts` — local fan-out and recording (`RECORD=recordings/x.nbl`); `SHARE=https://neoblender.flowith.io`
  streams through it to a new room.
- `client/` — decoding, the session model, the three.js theatre (`theatre.ts`), replay pacing (`lapse.ts`),
  rooms (`room.ts`).
- `directions/darkroom/` — the viewer: annotation cursors for the agents, captions, the photo when a path trace
  arrives.
- `scenes/`, `agent-duo.ts` — the scripted two-agent watch build; `agent-live.ts`, `run-joint.ts`, `prompts/`
  — running real Claude Code and Codex on one session; `hooks/` — an agent's thoughts into the relay.
- `tools/` — `record-vt.ts` (frame-exact video), `deliver.ts` (stills, video, contact sheet), `live-check.ts`
  (what viewers really see, in real time), `cdp.ts`.

```bash
bun install --frozen-lockfile
bun test client/geometry.test.ts        # recorded and synthetic geometry, no GPU or room
bun build.ts                            # the viewer bundle
bun relay.ts                           # local relay on :7788
bun agent-duo.ts                       # the scripted build, through the relay
```
