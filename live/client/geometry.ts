// One decoder for the live stage and the lightweight view. Geometry
// remains shared by ID. Only old, unaligned float blobs need a copy.
import * as THREE from "three";
import type { MeshMsg } from "./live";

export type MeshBlob = { buf: ArrayBuffer; off: number; m: MeshMsg };

export function decodeGeometry({ buf, off, m }: MeshBlob): THREE.BufferGeometry {
  if (![m.nv, m.nt, off].every(n => Number.isSafeInteger(n) && n >= 0) || off > buf.byteLength)
    throw new RangeError("Invalid live mesh counts or offset");
  const g = m.enc === "q16w" ? decodeQ16w(buf, off, m) : decodeFloats(buf, off, m);
  g.computeBoundingBox();
  g.computeBoundingSphere();
  return g;
}

function decodeFloats(buf: ArrayBuffer, off: number, m: MeshMsg) {
  const length = 12 * ((m.n ? 2 : 1) * m.nv + m.nt);
  if (length > buf.byteLength - off) throw new RangeError("Truncated live mesh");
  if (off % 4) {
    buf = buf.slice(off, off + length);
    off = 0;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(buf, off, m.nv * 3), 3));
  let o = off + m.nv * 12;
  if (m.n) {
    g.setAttribute("normal", new THREE.BufferAttribute(new Float32Array(buf, o, m.nv * 3), 3));
    o += m.nv * 12;
  }
  g.setIndex(new THREE.BufferAttribute(new Uint32Array(buf, o, m.nt * 3), 1));
  // Engine normals can be degenerate at tight bevels (zero or NaN): one bad normal makes a blinding glint.
  let bad = !m.n;
  if (m.n) {
    const nrm = g.getAttribute("normal") as THREE.BufferAttribute;
    for (let i = 0; i < nrm.count && !bad; i++) {
      const l = Math.hypot(nrm.getX(i), nrm.getY(i), nrm.getZ(i));
      if (!(l > 0.5 && l < 1.5)) bad = true;
    }
  }
  if (bad) {
    g.deleteAttribute("normal");
    g.computeVertexNormals();
  }
  return g;
}

/** v2 meshes: welded u16 vertices in the mesh's box, zigzag-delta varint triangles; normals rebuilt with the
 * engine's own rule (smooth below `smooth` degrees, creased above), so the shading matches its renders. */
function decodeQ16w(buf: ArrayBuffer, off: number, m: MeshMsg) {
  const lo = m.min!, hi = m.max!;
  const len = m.len;
  if (len === undefined || !Number.isSafeInteger(len) || len < 6 * m.nv + 3 * m.nt || len > buf.byteLength - off)
    throw new RangeError("Invalid quantized mesh length");
  const q = new DataView(buf, off, len);
  const pos = new Float32Array(m.nv * 3);
  for (let i = 0; i < m.nv * 3; i++) {
    const k = i % 3;
    pos[i] = lo[k] + (q.getUint16(i * 2, true) / 65535) * (hi[k] - lo[k]);
  }
  const idx = new Uint32Array(m.nt * 3);
  let p = m.nv * 6, prev = 0;
  for (let i = 0; i < idx.length; i++) {
    let z = 0, shift = 0, b = 0;
    do {
      if (shift > 28) throw new RangeError("Invalid live mesh index delta");
      b = q.getUint8(p++);
      z += (b & 0x7f) * (1 << shift);
      shift += 7;
    } while (b & 0x80);
    const d = z % 2 ? -(z + 1) / 2 : z / 2;
    prev += d;
    if (prev < 0 || prev >= m.nv) throw new RangeError("Live mesh index out of range");
    idx[i] = prev;
  }
  const crease = THREE.MathUtils.degToRad(m.smooth > 0 ? m.smooth : 1);
  return creasedNormals(pos, idx, crease);
}

/** Smooth normals within the engine's crease angle, weighted by face area: a big flat cap stays flat instead of
 *  bending toward its small chamfer (equal weights fan a disc into visible wedges). Returns indexed geometry: a
 *  vertex is split only where its corners' normals differ (a crease), so a smooth surface keeps one vertex per
 *  point — about a third of the memory and vertex work of one vertex per corner, with the same shading. */
function creasedNormals(P: Float32Array, idx: Uint32Array, crease: number) {
  const nt = idx.length / 3, nv = P.length / 3;
  const fn = new Float32Array(nt * 3), un = new Float32Array(nt * 3);
  for (let t = 0; t < nt; t++) {
    const a = idx[t * 3] * 3, b = idx[t * 3 + 1] * 3, c = idx[t * 3 + 2] * 3;
    const ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2];
    const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
    const l = Math.sqrt(x * x + y * y + z * z);
    fn[t * 3] = x;
    fn[t * 3 + 1] = y;
    fn[t * 3 + 2] = z;
    if (l > 0) (un[t * 3] = x / l), (un[t * 3 + 1] = y / l), (un[t * 3 + 2] = z / l);
  }
  const start = new Uint32Array(nv + 1);
  for (let i = 0; i < idx.length; i++) start[idx[i] + 1]++;
  for (let v = 0; v < nv; v++) start[v + 1] += start[v];
  const fill = start.slice(0, nv), tris = new Uint32Array(idx.length);
  for (let i = 0; i < idx.length; i++) tris[fill[idx[i]]++] = (i / 3) | 0;
  const cos = Math.cos(crease);
  // Output vertices: one per (point, normal); per point a short chain of the ones made so far.
  let cap = Math.max(16, Math.ceil(nv * 1.25));
  let outP = new Float32Array(cap * 3), outN = new Float32Array(cap * 3), next = new Int32Array(cap);
  const head = new Int32Array(nv).fill(-1);
  const outI = new Uint32Array(idx.length);
  let count = 0;
  for (let i = 0; i < idx.length; i++) {
    const v = idx[i], t = (i / 3) | 0;
    let x = 0, y = 0, z = 0;
    for (let j = start[v]; j < start[v + 1]; j++) {
      const s = tris[j];
      if (un[t * 3] * un[s * 3] + un[t * 3 + 1] * un[s * 3 + 1] + un[t * 3 + 2] * un[s * 3 + 2] < cos) continue;
      x += fn[s * 3];
      y += fn[s * 3 + 1];
      z += fn[s * 3 + 2];
    }
    const l = Math.sqrt(x * x + y * y + z * z);
    if (l > 0) (x /= l), (y /= l), (z /= l);
    else {
      x = un[t * 3]; y = un[t * 3 + 1]; z = un[t * 3 + 2];
      if (!x && !y && !z) z = 1;
    }
    let k = head[v];
    while (k >= 0 && outN[k * 3] * x + outN[k * 3 + 1] * y + outN[k * 3 + 2] * z < 0.99999) k = next[k];
    if (k < 0) {
      if (count === cap) {
        cap *= 2;
        const p2 = new Float32Array(cap * 3), n2 = new Float32Array(cap * 3), x2 = new Int32Array(cap);
        p2.set(outP), n2.set(outN), x2.set(next);
        (outP = p2), (outN = n2), (next = x2);
      }
      k = count++;
      outP[k * 3] = P[v * 3];
      outP[k * 3 + 1] = P[v * 3 + 1];
      outP[k * 3 + 2] = P[v * 3 + 2];
      outN[k * 3] = x;
      outN[k * 3 + 1] = y;
      outN[k * 3 + 2] = z;
      next[k] = head[v];
      head[v] = k;
    }
    outI[i] = k;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(outP.slice(0, count * 3), 3));
  g.setAttribute("normal", new THREE.BufferAttribute(outN.slice(0, count * 3), 3));
  g.setIndex(new THREE.BufferAttribute(outI, 1));
  return g;
}
