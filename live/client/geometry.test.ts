// Exercise real Three.js geometry and instance buffers without opening a WebGL context.
import { test, expect } from "bun:test";
import { readFileSync } from "node:fs";
import * as THREE from "three";
import { decode, Session, type Frame, type MeshMsg, type SceneMsg } from "./live";
import { decodeGeometry } from "./geometry";
import { Theatre } from "./theatre";
import { isPhoto } from "./lapse";

test("relighting displays a finished still and viewport checks stay on the scene", () => {
  const h = { ...frame("call").h, tool: "nb_render", args: { mode: "relight" } };
  expect(isPhoto(h)).toBe(true);
  expect(isPhoto({ ...h, tool: "nb_eval" })).toBe(false);
  expect(isPhoto({ ...h, args: { mode: "studio" } })).toBe(false);
});

const mat = { c: [0.3, 0.4, 0.5], met: 0, r: 0.5, t: 0, ior: 1.5, e: [0, 0, 0], a: 1, cc: 0 };
const id = new THREE.Matrix4().toArray();
const triangle = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
const face = new Uint32Array([0, 1, 2]);
function blob(off: number) {
  const buf = new ArrayBuffer(off + 84);
  new Uint8Array(buf, off).set(new Uint8Array(triangle.buffer));
  new Uint8Array(buf, off + 72).set(new Uint8Array(face.buffer));
  return { buf, off, m: { off, nv: 3, nt: 1, n: true, h: "mesh", smooth: 35 } };
}

test("old unaligned float sections and new aligned sections both decode", () => {
  for (const off of [21, 22, 23, 24]) {
    const b = blob(off);
    const g = decodeGeometry(b);
    expect([...g.getAttribute("position").array]).toEqual([...triangle.slice(0, 9)]);
    expect([...g.getAttribute("normal").array]).toEqual([...triangle.slice(9)]);
    expect([...g.index!.array]).toEqual([...face]);
    expect(g.getAttribute("position").array.buffer === b.buf).toBe(off === 24);
  }
  expect(() => decodeGeometry({ ...blob(21), off: 22 })).toThrow();
});

test("quantized sections reject truncated or out-of-range indices", () => {
  const buf = new ArrayBuffer(21);
  const m: MeshMsg = { h: "a", enc: "q16w", off: 0, nv: 3, nt: 1, n: false, smooth: 30, len: 21, min: [0, 0, 0], max: [1, 1, 0] };
  const b = { buf, off: 0, m };
  const data = new Uint8Array(buf);
  data.set([255, 255], 6);
  data.set([255, 255], 14);
  data.set([0, 2, 2], 18);
  const g = decodeGeometry(b);
  expect([...g.index!.array]).toEqual([0, 1, 2]);
  expect([...g.getAttribute("normal").array]).toEqual([...triangle.slice(9)]);
  data[20] = 4;
  expect(() => decodeGeometry(b)).toThrow();
  m.len = 20;
  expect(() => decodeGeometry(b)).toThrow();
});

function surface(points: number[], faces: number[], smooth: number) {
  const buf = new ArrayBuffer(4 * (points.length + faces.length));
  new Float32Array(buf, 0, points.length).set(points);
  new Uint32Array(buf, 4 * points.length, faces.length).set(faces);
  const g = decodeGeometry({
    buf,
    off: 0,
    m: { h: "test", n: false, nv: points.length / 3, nt: faces.length / 3, smooth, off: 0 },
  });
  const normals = g.getAttribute("normal").array;
  return (corner: number) => {
    const j = 3 * g.index!.getX(corner);
    return [...normals.slice(j, j + 3)];
  };
}

test("corner weighting follows the native bevel rule and disconnected faces stay separate", () => {
  const pts = [0, 0, 0, 1, 0, 0, 0, 100, 0, 0, 0, 1, -1, 0, 0, 0, -1, 0];
  const faces = [0, 1, 2, 1, 0, 3, 0, 4, 5, 0, 0, 1];
  const smooth = surface(pts, faces, 180);
  expect(smooth(0)).toEqual(smooth(4));
  expect(smooth(0)[1]).toBeCloseTo(Math.SQRT1_2, 6);
  expect(smooth(0)[2]).toBeCloseTo(Math.SQRT1_2, 6);
  expect(smooth(6)).toEqual([0, 0, 1]);
  expect(smooth(9).every(Number.isFinite)).toBe(true);
  const sharp = surface(pts, faces, 89);
  expect(sharp(0)).toEqual([0, 0, 1]);
  expect(sharp(4)).toEqual([0, 1, 0]);
  const nonManifold = surface(pts, [...faces, 0, 1, 5], 180);
  expect(nonManifold(0)).toEqual([0, 0, 1]);
  expect(nonManifold(4)).toEqual([0, 1, 0]);
  expect(nonManifold(12)).toEqual([0, 0, -1]);
  expect(smooth(0)[1]).toBeCloseTo(Math.SQRT1_2, 6); // later calls do not mutate the result
});

test("opposite windings that cancel fall back to each face's own normal", () => {
  const normal = surface([0, 0, 0, 1, 0, 0, 0, 0, 1], [0, 1, 2, 0, 2, 1], 180);
  for (let i = 0; i < 3; i++) {
    expect(normal(i).map((v) => v || 0)).toEqual([0, -1, 0]);
    expect(normal(i + 3).map((v) => v || 0)).toEqual([0, 1, 0]);
  }
});

function scene(r = 0.5, matrix = id): SceneMsg {
  return {
    materials: { paint: { ...mat, r } },
    objects: [{ id: "a", mesh: "mesh", mat: "paint", m: matrix, vis: true }],
    lights: [],
    camera: { pos: [0, 0, 1], target: [0, 0, 0], lens: 50, sensor: 36 },
    aabb: [
      { x: 0, y: 0, z: 0 },
      { x: 1, y: 1, z: 0 },
    ],
  };
}
function frame(kind: Frame["h"]["kind"], next?: SceneMsg): Frame {
  return { h: { v: 2, kind, t_emit: 0, scene: next }, blobs: new ArrayBuffer(0), blobOff: 0, tRelay: 0, tRecv: 0 };
}
test("outlines precede calls, material edits count and resetting releases old resources", () => {
  const sess = new Session();
  const prelude = frame("meshes");
  prelude.h.omitted = [{ h: "mesh", nt: 1, min: [0, 0, 0], max: [1, 1, 0] }];
  sess.push(prelude);
  expect(sess.omitted.has("mesh")).toBe(true);
  const first = frame("call", scene());
  first.imageUrl = URL.createObjectURL(new Blob(["image"]));
  sess.push(first);
  sess.push(frame("call", scene()));
  sess.push(frame("call", scene(0.9)));
  sess.push(frame("call", scene(0.9, new THREE.Matrix4().makeTranslation(1, 0, 0).toArray())));
  expect(sess.steps.map((s) => s.changed)).toEqual([[], [], ["a"], ["a"]]);
  sess.meshBlobs.set("mesh", blob(21));
  const revoked: string[] = [];
  const saved = URL.revokeObjectURL;
  try {
    URL.revokeObjectURL = (url: string) => {
      revoked.push(url);
      saved.call(URL, url);
    };
    sess.push(frame("reset"));
  } finally {
    URL.revokeObjectURL = saved;
  }
  expect(revoked).toEqual([first.imageUrl]);
  expect(sess.meshBlobs.size + sess.omitted.size + sess.steps.length).toBe(0);
});

// Bypass the renderer constructor. All logic exercised below uses CPU-side objects.
function stage() {
  const view = Object.create(Theatre.prototype);
  return Object.assign(view, {
    root: new THREE.Group(),
    look: { envIntensity: 1, develop: { edge: { color: 0, width: 0 }, clay: 0, lines: { keep: 0 } } },
    parts: new Map(),
    geoms: new Map(),
    flags: [],
    dims: [],
    batches: new Map(),
    batchedAt: 0,
    sceneBox: new THREE.Box3(),
    subjectBox: new THREE.Box3(),
    heroBox: new THREE.Box3(),
    fitGround() {},
    attend() {},
    weigh() {},
  });
}

test("a vertical sheet can replace an outline, resize and release its resources", () => {
  const view = stage();
  const sess = new Session();
  sess.omitted.set("mesh", { nt: 1, min: [0, 0, 0], max: [1, 1, 0] });
  view.show(sess, scene(), false);
  expect(view.parts.get("a").outline).toBe(true);
  sess.meshBlobs.set("mesh", blob(21));
  view.show(sess, scene(), false);
  expect(view.parts.get("a").outline).toBe(false);
  view.show(sess, scene(0.5, new THREE.Matrix4().makeScale(2, 2, 1).toArray()), true);
  expect(view.parts.get("a").grow.from.toArray().every(Number.isFinite)).toBe(true);
  let released = 0;
  for (const g of view.geoms.values()) g.addEventListener("dispose", () => released++);
  view.clear();
  expect(released).toBe(0);
  view.clear(true);
  expect(released).toBe(2);
  expect(view.geoms.size).toBe(0);
});

test("unique materials allocate no batches, repeated replacement reuses storage", () => {
  const view = stage();
  const shared = decodeGeometry(blob(0));
  for (let i = 0; i < 200; i++) {
    const p = view.part(String(i), shared, mat, id);
    view.parts.set(p.id, p);
    p.matKey = JSON.stringify({ ...mat, r: i * 0.001 });
  }
  view.consolidate(500);
  expect(view.batches.size).toBe(0);
  const a = view.parts.get("0"),
    b = view.parts.get("1");
  b.matKey = a.matKey;
  view.consolidate(1000);
  const batch = a.batched.b;
  expect(batch.mesh.instanceCount).toBe(2);
  const cap = [batch.capV, batch.capI, batch.capN];
  for (let i = 0; i < 256; i++) {
    view.unbatch(b);
    b.mesh.geometry = decodeGeometry(blob(i % 4));
    view.batch(b);
    expect(batch.mesh.instanceCount).toBe(2);
  }
  expect([batch.capV, batch.capI, batch.capN]).toEqual(cap);
  expect(batch.geo.size).toBeLessThanOrEqual(Math.floor(cap[0] / 3));
  view.unbatch(a);
  view.unbatch(b);
  expect(view.batches.size).toBe(0);
  view.clear(true);
});

for (const name of ["duo", "real"])
  test("decode all recorded meshes in " + name, () => {
    const src = readFileSync(new URL("../recordings/" + name + ".nbl", import.meta.url));
    const sess = new Session();
    let count = 0;
    for (let p = 0; p < src.length;) {
      const size = src.readUInt32LE(p);
      const f = decode(Uint8Array.from(src.subarray(p + 4, p + 4 + size)).buffer);
      sess.push(f);
      for (const m of f.h.meshes ?? []) {
        const g = decodeGeometry(sess.meshBlobs.get(m.h)!);
        expect(g.index!.count).toBe(m.nt * 3);
        expect(Number.isFinite(g.boundingSphere!.radius)).toBe(true);
        expect(g.getAttribute("normal").count).toBe(g.getAttribute("position").count);
        const box = g.boundingBox!.clone();
        const sphere = g.boundingSphere!.clone();
        g.computeBoundingBox();
        g.computeBoundingSphere();
        expect(g.boundingBox!.equals(box)).toBe(true);
        expect(g.boundingSphere!.equals(sphere)).toBe(true);
        const normals = g.getAttribute("normal").array;
        let worst = 0;
        for (let i = 0; i < normals.length; i += 3) {
          worst = Math.max(worst, Math.abs(1 - Math.hypot(normals[i], normals[i + 1], normals[i + 2])));
        }
        expect(worst).toBeLessThan(1e-5);
        count++;
        g.dispose();
      }
      p += 4 + size;
    }
    expect(count).toBeGreaterThan(0);
    sess.push(frame("reset"));
  });
