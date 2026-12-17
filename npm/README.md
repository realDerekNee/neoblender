# neoblender (WebAssembly)

NeoBlender's Rust engine compiled to WebAssembly: the `.nb` modeling DSL, lint, binary glTF export,
studio previews (4-view quad, single views, 3x3 animation filmstrip), dimensioned SVG blueprints and the
CPU path tracer. One ~0.9 MB `.wasm` (~0.38 MB gzipped), no native dependencies, runs in Node >= 18 and
in browsers.

Output is the same as the native `hb` CLI: the `.glb`, studio and filmstrip PNGs are byte-identical to
`hb` built with `--features portable-math` (see "Determinism" below); path-traced PNGs too when the
native run uses the same denoiser and tone map (`HB_OIDN=0 HB_AGX_ANALYTIC=1`).

## CLI

This package is private and has not been published. Build from source (below), then install the locally generated tarball in your project to use the following offline CLI commands.

```bash
npx --offline neoblender eval scene.nb --out scene.glb --render quad.png
npx --offline neoblender eval scene.nb --lint --filmstrip strip.png --draw plan.svg -W 1200 -H 900
npx --offline neoblender eval scene.nb --pathtrace pt.png -W 640 -H 480 -s 16
cat scene.nb | npx --offline neoblender eval - --json
npx --offline neoblender skill        # DSL cheatsheet for agents
```

Flags and printed lines match `neoblender eval` (`LINT:`, `EXPORT`, `STUDIO`, `SCENE:` ..., errors as
`error: L3: ...` with exit code 1).

Use `eval --require-expect` to write outputs only if at least one `expect(...)` was
declared and every check passed. Both `evaluate` and `Scene.eval` support
`{ requireExpect: true }`. A rejected change leaves the session intact, even on reset.
The default returns `expect` and `expect_text` when checks exist. GLB export samples
IK to joint rotations and leaves editable IK targets in the session.

## Library

```js
import { evaluate } from 'neoblender';

const r = await evaluate(src, { render: 'quad', filmstrip: true });
r.summary;      // objects (material, tris, watertight, bounds), frames, ...
r.materials;    // PBR parameters by material name
r.lint.text;    // lint findings ('' when clean); r.lint.cliText is what `neoblender eval --lint` prints
r.glb;          // Uint8Array, binary glTF
r.render;       // Uint8Array, PNG
```

Incremental sessions (like the MCP server's `reset: false`):

```js
import { init, Scene } from 'neoblender';
await init();                       // browsers: fetches neoblender_wasm_bg.wasm next to index.js
const s = new Scene();
s.eval('base = box(1, 1, 0.2) | mat("oak_wood")');
s.snapshot('v1');
s.eval('cap = cyl(0.2, 0.3) | on(base)', { reset: false });
const png = s.renderStudio({ width: 800, height: 600, view: 'iso' });
const { png: pt } = s.renderPathtrace({ width: 640, height: 480, samples: 16 });
s.free();
```

Script errors throw `NeoBlenderError` (`kind: "eval"`) with the CLI's message. In browsers you can pass
your own URL / `Response` / bytes to `init()`, or call `initFromBytes()`.

## What is not in the WebAssembly build

Everything that needs threads, `dlopen`, subprocesses, sockets or the filesystem stays native-only:

- `.blend` output, Cycles / EEVEE renders, `neoblender inspect` (persistent Blender daemon over a Unix socket)
- MP4 / GIF video (ffmpeg subprocess)
- OIDN denoising (dlopen of Blender's library): the path tracer uses the built-in A-Trous filter
- Blender's exact AgX LUT (read from Blender.app): the analytic AgX fit is used
- `load("mesh.glb")` and `.obj` / `.stl` / `.3mf` / `.usda` export (file-based APIs); `.glb` export works
- `neoblender mcp`, `neoblender serve`
- Multithreading: everything runs on one thread (studio quad ~0.1 s; a 640x480 path trace at the default
  12 spp takes 3.5-10 s in Node on an Apple M6, vs well under 1 s for native `hb` on the GPU)

## Determinism

The native and WASM builds run the same code, but the C math library differs: macOS/glibc `sin`,
`cos`, `powf`, ... and the pure-Rust `libm` used on wasm32 disagree in the last bit for some inputs. That
moves a few `.glb` floats by one ulp and a few preview pixels by one level. `hb` built with
`cargo build --release -p neoblender-cli --features portable-math` uses the same `libm` and is byte-identical
to this package. `npm test` checks that against `../target/release/neoblender` (or `--hb <path>`).

## Building from source

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130    # must match the wasm-bindgen crate version
brew install binaryen                                # optional: wasm-opt
npm/scripts/build-wasm.sh                            # -> npm/pkg/
cd npm && npm test && npm run bench && npm pack
```

`PROFILE=wasm-min` gives the smallest binary (opt-level z, ~0.84 MB / 0.35 MB gzip, ~1.5x slower
rendering); `FEATURES=--no-default-features` leaves out the path tracer.
