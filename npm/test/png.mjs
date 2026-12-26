// Minimal PNG decoder (8-bit RGBA / RGB / indexed, non-interlaced) for comparing renders pixel by pixel.
import { inflateSync } from 'node:zlib';

export function decodePng(buf) {
  const b = Buffer.from(buf);
  let off = 8, width = 0, height = 0, ctype = 0;
  const idat = [];
  let palette, alpha;
  while (off < b.length) {
    const len = b.readUInt32BE(off);
    const type = b.toString('latin1', off + 4, off + 8);
    const data = b.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0); height = data.readUInt32BE(4);
      if (data[8] !== 8 || data[12] !== 0) throw new Error('unsupported PNG');
      ctype = data[9];
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') alpha = data;
    else if (type === 'IDAT') idat.push(data);
    off += 12 + len;
  }
  const bpp = ctype === 6 ? 4 : ctype === 2 ? 3 : ctype === 3 && palette ? 1 : 0;
  if (!bpp) throw new Error('unsupported PNG color type ' + ctype);
  const raw = inflateSync(Buffer.concat(idat));
  const stride = width * bpp;
  const out = Buffer.alloc(width * height * 4);
  let prev = Buffer.alloc(stride);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (stride + 1)];
    const line = Buffer.from(raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)));
    for (let x = 0; x < stride; x++) {
      const a = x >= bpp ? line[x - bpp] : 0, up = prev[x], c = x >= bpp ? prev[x - bpp] : 0;
      let v = line[x];
      if (f === 1) v += a;
      else if (f === 2) v += up;
      else if (f === 3) v += (a + up) >> 1;
      else if (f === 4) { const p = a + up - c, pa = Math.abs(p - a), pb = Math.abs(p - up), pc = Math.abs(p - c); v += pa <= pb && pa <= pc ? a : pb <= pc ? up : c; }
      line[x] = v & 255;
    }
    for (let x = 0; x < width; x++) {
      if (ctype === 3) {
        const i = line[x], at = (y * width + x) * 4;
        if (3 * i + 3 > palette.length) throw new Error('invalid palette index');
        for (let k = 0; k < 3; k++) out[at + k] = palette[3 * i + k];
        out[at + 3] = alpha?.[i] ?? 255;
        continue;
      }
      for (let k = 0; k < bpp; k++) out[(y * width + x) * 4 + k] = line[x * bpp + k];
      if (bpp === 3) out[(y * width + x) * 4 + 3] = 255;
    }
    prev = line;
  }
  return { width, height, rgba: out };
}

/** Pixel statistics between two PNGs: differing pixels, max channel delta, PSNR (dB, Infinity if equal). */
export function comparePng(a, b) {
  const A = decodePng(a), B = decodePng(b);
  if (A.width !== B.width || A.height !== B.height) return { sameSize: false };
  let diffPx = 0, maxDelta = 0, se = 0;
  const n = A.width * A.height;
  for (let i = 0; i < n; i++) {
    let d = false;
    for (let k = 0; k < 4; k++) {
      const e = A.rgba[i * 4 + k] - B.rgba[i * 4 + k];
      if (e) { d = true; maxDelta = Math.max(maxDelta, Math.abs(e)); }
      if (k < 3) se += e * e;
    }
    if (d) diffPx++;
  }
  const mse = se / (n * 3);
  return { sameSize: true, pixels: n, diffPx, maxDelta, psnr: mse === 0 ? Infinity : 10 * Math.log10(255 * 255 / mse) };
}
