// One decoder for the live stage and the lightweight view. Geometry
// remains shared by ID. Only old, unaligned float blobs need a copy.
import * as THREE from "three";
import type { MeshMsg } from "./live";

export type MeshBlob = { buf: ArrayBuffer; off: number; m: MeshMsg };

export function decodeGeometry({ buf, off, m }: MeshBlob): THREE.BufferGeometry {
  if (![m.nv, m.nt, off].every((n) => Number.isSafeInteger(n) && n >= 0) || off > buf.byteLength)
    throw new RangeError("Invalid live mesh counts or offset");
  const g = m.enc === "q16w" ? decodeQ16w(buf, off, m) : decodeFloats(buf, off, m);
  // All decoded positions are contiguous XYZ triples. Reuse the box
  // for the sphere center instead of scanning it a second time.
  const p = g.getAttribute("position").array;
  const box = new THREE.Box3();
  const { min, max } = box;
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i],
      y = p[i + 1],
      z = p[i + 2];
    min.x = Math.min(min.x, x);
    max.x = Math.max(max.x, x);
    min.y = Math.min(min.y, y);
    max.y = Math.max(max.y, y);
    min.z = Math.min(min.z, z);
    max.z = Math.max(max.z, z);
  }
  const center = box.getCenter(new THREE.Vector3());
  let r2 = 0;
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i] - center.x,
      y = p[i + 1] - center.y,
      z = p[i + 2] - center.z;
    r2 = Math.max(r2, x * x + y * y + z * z);
  }
  g.boundingBox = box;
  g.boundingSphere = new THREE.Sphere(center, Math.sqrt(r2));
  return g;
}

function decodeFloats(buf: ArrayBuffer, off: number, m: MeshMsg) {
  const length = 12 * ((m.n ? 2 : 1) * m.nv + m.nt);
  if (length > buf.byteLength - off) throw new RangeError("Truncated live mesh");
  if (off % 4) {
    buf = buf.slice(off, off + length);
    off = 0;
  }
  const pos = new Float32Array(buf, off, m.nv * 3);
  const idx = new Uint32Array(buf, off + (m.n ? 24 : 12) * m.nv, m.nt * 3);
  for (let i = 0; i < idx.length; i++) {
    if (idx[i] >= m.nv) throw new RangeError("Live mesh index out of range");
  }
  if (!m.n) return creasedNormals(pos, idx, m.smooth);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  const normals = new Float32Array(buf, off + m.nv * 12, m.nv * 3);
  for (let i = 0; i < normals.length; i += 3) {
    const x = normals[i],
      y = normals[i + 1],
      z = normals[i + 2];
    const l2 = x * x + y * y + z * z;
    if (!(l2 > 0.25 && l2 < 2.25)) return creasedNormals(pos, idx, m.smooth);
  }
  g.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  return g;
}

/** v2 meshes: welded u16 vertices in the mesh's box, zigzag-delta varint triangles; normals rebuilt with the
 * engine's own rule (smooth below `smooth` degrees, creased above), so the shading matches its renders. */
function decodeQ16w(buf: ArrayBuffer, off: number, m: MeshMsg) {
  const lo = m.min!,
    hi = m.max!;
  const len = m.len;
  if (len === undefined || !Number.isSafeInteger(len) || len < 6 * m.nv + 3 * m.nt || len > buf.byteLength - off)
    throw new RangeError("Invalid quantized mesh length");
  const q = new DataView(buf, off, len);
  const pos = new Float32Array(m.nv * 3);
  const x0 = lo[0],
    y0 = lo[1],
    z0 = lo[2];
  const dx = hi[0] - x0,
    dy = hi[1] - y0,
    dz = hi[2] - z0;
  for (let i = 0; i < pos.length; i += 3) {
    pos[i] = x0 + (q.getUint16(i * 2, true) / 65535) * dx;
    pos[i + 1] = y0 + (q.getUint16(i * 2 + 2, true) / 65535) * dy;
    pos[i + 2] = z0 + (q.getUint16(i * 2 + 4, true) / 65535) * dz;
  }
  const idx = new Uint32Array(m.nt * 3);
  let p = m.nv * 6,
    prev = 0;
  for (let i = 0; i < idx.length; i++) {
    // Adjacent corners usually differ by only a few indices.
    let b = q.getUint8(p++);
    if (b < 128) {
      prev += (b >>> 1) ^ -(b & 1);
    } else {
      let z = b & 0x7f,
        shift = 7;
      do {
        if (shift > 28) throw new RangeError("Invalid live mesh index delta");
        b = q.getUint8(p++);
        z += (b & 0x7f) * (1 << shift);
        shift += 7;
      } while (b & 0x80);
      prev += z % 2 ? -(z + 1) / 2 : z / 2;
    }
    if (prev < 0 || prev >= m.nv) throw new RangeError("Live mesh index out of range");
    idx[i] = prev;
  }
  return creasedNormals(pos, idx, m.smooth);
}

// A recording can contain thousands of small mesh sections. Reuse
// temporary arrays across synchronous decodes, retaining at most 3.5 MiB.
// The position, normal and index arrays returned to Three are never shared.
function scratch(n: number, vertices: number) {
  return {
    unit: new Float64Array(n),
    weights: new Float32Array(n),
    next: new Uint32Array(n),
    head: new Uint32Array(vertices),
    owner: new Uint32Array(vertices),
    pair: new Int32Array(vertices),
  };
}
type Scratch = ReturnType<typeof scratch>;
let cached = scratch(0, 0);
function temporary(n: number, vertices: number): Scratch {
  if (Math.max(n, vertices) > 131072) return scratch(n, vertices);
  if (n > cached.next.length || vertices > cached.head.length) {
    const grow = (size: number) => 2 ** Math.ceil(Math.log2(Math.max(256, size)));
    cached = scratch(grow(Math.max(n, cached.next.length)), grow(Math.max(vertices, cached.head.length)));
  } else {
    cached.head.fill(0, 0, vertices);
  }
  return cached;
}

/** Visit an undirected edge once, uniting both endpoint corners only
 * when exactly two incident faces meet the native smooth-angle rule. */
function creasedNormals(P: Float32Array, idx: Uint32Array, degrees = 35) {
  const n = idx.length;
  const buffers = temporary(n, P.length / 3);
  const links = new Uint32Array(n);
  const count = groupCorners(P, idx, degrees, buffers, links);
  return assembleGeometry(P, idx, buffers.unit, buffers.weights, links, count);
}

// The parent of a corner is always at or before the corner in triangle
// order. All merges happen on the smaller endpoint of the shared edge.
function groupCorners(P: Float32Array, idx: Uint32Array, degrees: number, work: Scratch, parent: Uint32Array) {
  const nv = P.length / 3,
    n = idx.length;
  const { unit, weights, head, next, owner, pair } = work;
  let count = n;
  for (let t = 0; t < n; t += 3) {
    parent[t] = t;
    parent[t + 1] = t + 1;
    parent[t + 2] = t + 2;
    const a = idx[t] * 3,
      b = idx[t + 1] * 3,
      c = idx[t + 2] * 3;
    const ux = P[b] - P[a],
      uy = P[b + 1] - P[a + 1],
      uz = P[b + 2] - P[a + 2];
    const vx = P[c] - P[a],
      vy = P[c + 1] - P[a + 1],
      vz = P[c + 2] - P[a + 2];
    const x = uy * vz - uz * vy,
      y = uz * vx - ux * vz,
      z = ux * vy - uy * vx;
    const len = Math.sqrt(x * x + y * y + z * z);
    if (!(len >= 1e-24)) {
      unit[t] = unit[t + 1] = 0;
      unit[t + 2] = 1;
      weights[t] = weights[t + 1] = weights[t + 2] = 1;
      continue;
    }
    unit[t] = x / len;
    unit[t + 1] = y / len;
    unit[t + 2] = z / len;
    if (degrees <= 0) {
      // Consecutive coplanar triangles can use the same output vertex.
      weights[t] = weights[t + 1] = weights[t + 2] = 1;
      for (let i = t; i < t + 3; i++) {
        const v = idx[i],
          last = head[v] - 1,
          s = last - (last % 3);
        if (last >= 0 && unit[t] === unit[s] && unit[t + 1] === unit[s + 1] && unit[t + 2] === unit[s + 2]) {
          parent[i] = last;
          count--;
        } else {
          head[v] = i + 1;
        }
      }
      continue;
    }
    const dot = ux * vx + uy * vy + uz * vz;
    const uu = ux * ux + uy * uy + uz * uz;
    const vv = vx * vx + vy * vy + vz * vz;
    const wa = Math.acos(Math.max(-1, Math.min(1, dot / Math.sqrt(uu * vv))));
    const dx = vx - ux,
      dy = vy - uy,
      dz = vz - uz;
    const wb = Math.acos(Math.max(-1, Math.min(1, (uu - dot) / Math.sqrt(uu * (dx * dx + dy * dy + dz * dz)))));
    weights[t] = wa;
    weights[t + 1] = wb;
    weights[t + 2] = Math.max(0, Math.PI - wa - wb);
    // Group edges by their smaller endpoint. Store one-based offsets.
    for (let i = t; i < t + 3; i++) {
      const lo = Math.min(idx[i], idx[i === t + 2 ? t : i + 1]);
      next[i] = head[lo];
      head[lo] = i + 1;
    }
  }
  function root(i: number) {
    while (parent[i] !== i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  }
  function join(a: number, b: number) {
    a = root(a);
    b = root(b);
    if (a !== b) {
      // Keep the first corner as root so output indices are already
      // available when later faces contribute to this fan.
      parent[Math.max(a, b)] = Math.min(a, b);
      count--;
    }
  }
  if (degrees > 0) {
    const cos = Math.cos((degrees * Math.PI) / 180),
      all = degrees >= 179.9;
    for (let v = 0; v < nv; v++) {
      const first = head[v] - 1;
      if (first < 0 || !next[first]) continue;
      for (let i = first; i >= 0; i = next[i] - 1) {
        const j = i % 3 === 2 ? i - 2 : i + 1;
        const x = idx[i] + idx[j] - v;
        if (!owner[x]) owner[x] = i + 1;
        else pair[x] = pair[x] ? -1 : i + 1;
      }
      for (let i = first; i >= 0; i = next[i] - 1) {
        const j = i % 3 === 2 ? i - 2 : i + 1;
        const x = idx[i] + idx[j] - v;
        const p = pair[x];
        owner[x] = pair[x] = 0;
        if (p <= 0) continue;
        const k = p - 1;
        const t = i - (i % 3),
          s = k - (k % 3);
        if (!all && unit[t] * unit[s] + unit[t + 1] * unit[s + 1] + unit[t + 2] * unit[s + 2] < cos) continue;
        const l = k % 3 === 2 ? k - 2 : k + 1;
        if (idx[i] === idx[k]) {
          join(i, k);
          join(j, l);
        } else {
          join(i, l);
          join(j, k);
        }
      }
    }
  }
  return count;
}

function assembleGeometry(
  P: Float32Array,
  idx: Uint32Array,
  unit: Float64Array,
  weights: Float32Array,
  indices: Uint32Array,
  count: number,
) {
  const n = idx.length;
  const pos = new Float32Array(count * 3),
    normals = new Float32Array(count * 3);
  let cursor = 0;
  for (let i = 0; i < n; i++) {
    // Parent links always point backwards. Once visited, that slot
    // already holds the final vertex ID, so reuse the link buffer.
    const r = indices[i],
      id = r === i ? cursor++ : indices[r];
    indices[i] = id;
    const dest = id * 3,
      t = i - (i % 3);
    if (r === i) {
      const a = idx[i] * 3;
      pos[dest] = P[a];
      pos[dest + 1] = P[a + 1];
      pos[dest + 2] = P[a + 2];
    }
    const w = weights[i];
    normals[dest] += unit[t] * w;
    normals[dest + 1] += unit[t + 1] * w;
    normals[dest + 2] += unit[t + 2] * w;
  }
  let cancelled: Set<number> | undefined;
  for (let i = 0; i < normals.length; i += 3) {
    const x = normals[i],
      y = normals[i + 1],
      z = normals[i + 2];
    const length = Math.sqrt(x * x + y * y + z * z);
    if (length > 1e-12) {
      normals[i] = x / length;
      normals[i + 1] = y / length;
      normals[i + 2] = z / length;
    } else {
      (cancelled ??= new Set()).add(i / 3);
    }
  }
  const g = new THREE.BufferGeometry();
  // Oppositely wound faces can cancel exactly. Match the native fallback
  // to each face's own normal, splitting just the affected corners.
  if (cancelled) {
    let size = count - cancelled.size;
    for (const i of indices) if (cancelled.has(i)) size++;
    const p = new Float32Array(size * 3),
      nrm = new Float32Array(size * 3);
    p.set(pos);
    nrm.set(normals);
    const seen = new Set<number>();
    for (let i = 0; i < n; i++) {
      const id = indices[i];
      if (!cancelled.has(id)) continue;
      const dst = seen.has(id) ? cursor++ : id;
      const t = i - (i % 3);
      seen.add(id);
      p.set(pos.subarray(id * 3, id * 3 + 3), dst * 3);
      nrm.set(unit.subarray(t, t + 3), dst * 3);
      indices[i] = dst;
    }
    g.setAttribute("position", new THREE.BufferAttribute(p, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(nrm, 3));
  } else {
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("normal", new THREE.BufferAttribute(normals, 3));
  }
  g.setIndex(new THREE.BufferAttribute(indices, 1));
  return g;
}
