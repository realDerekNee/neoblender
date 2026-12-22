const f = (v: number) => +v.toFixed(5);
const P = (pts: number[][]) => "[" + pts.map((p) => "(" + p.map(f).join(",") + ")").join(",") + "]";
// Case flank: radius as a function of z (case space), from the revolve profile.
const prof = (r: number) => [[r - 0.0013, -0.00425], [r - 0.0005, -0.0039], [r - 0.0001, -0.0031], [r + 0.00015, -0.0012], [r + 0.0002, 0], [r + 0.00015, 0.0012], [r - 0.0001, 0.0031], [r - 0.0005, 0.0039], [r - 0.0013, 0.00425]];
const radiusAt = (r: number, z: number) => {
  const p = prof(r);
  for (let i = 0; i < p.length - 1; i++) if (z >= p[i][1] && z <= p[i + 1][1]) { const k = (z - p[i][1]) / (p[i + 1][1] - p[i][1]); return p[i][0] + k * (p[i + 1][0] - p[i][0]); }
  return r - 0.0013;
};
// One lug (+y side, centred on x = cx): rounded sections along y; the first section lies on the case flank.
export function lug(r: number, cx: number, sign: number, n = 16) {
  const yTip = r + 0.0062;
  const sec = (t: number) => {
    const top = 0.0031 - 0.0047 * Math.pow(t, 2.1), bot = -0.0038 + 0.0004 * Math.pow(t, 1.6);
    const w = (0.0044 - 0.0006 * t) / 2, h = (top - bot) / 2, zc = (top + bot) / 2, rr = Math.min(0.0011, h * 0.9, w * 0.9);
    const pts: number[][] = [];
    for (const [ax, az, a0] of [[w - rr, h - rr, 0], [-(w - rr), h - rr, 90], [-(w - rr), -(h - rr), 180], [w - rr, -(h - rr), 270]])
      for (let k = 0; k <= 3; k++) { const a = ((a0 + k * 30) * Math.PI) / 180; pts.push([ax + Math.cos(a) * rr, zc + az + Math.sin(a) * rr]); }
    return pts; // [x offset, z]
  };
  const rings: number[][][] = [];
  const s0 = sec(0);
  const y0 = Math.max(...s0.map(([dx, z]) => Math.sqrt(Math.max(0, radiusAt(r, z) ** 2 - (cx + dx) ** 2))));
  rings.push(s0.map(([dx, z]) => [cx + dx, sign * (Math.sqrt(Math.max(0, radiusAt(r, z) ** 2 - (cx + dx) ** 2)) - 0.00005), z]));
  for (let i = 1; i <= n; i++) {
    const t = i / n, y = y0 + 0.0003 + t * (yTip - y0 - 0.0003);
    rings.push(sec(t).map(([dx, z]) => [cx + dx, sign * y, z]));
  }
  const rs = sign > 0 ? rings : rings.map((r) => [...r].reverse());
  return "[" + rs.map((r) => P(r)).join(",") + "]";
}
export const caseProfile = (r: number) => P([[0, -0.00425], ...prof(r), [0, 0.00425]]);
if (false) {
  const r = 0.02, cx = 0.0112;
  const lines = [`case = revolve(profile=${caseProfile(r)}, segs=144)`];
  let k = 0;
  for (const sx of [1, -1]) for (const sy of [1, -1]) lines.push(`lug_${k++} = loft(rings=${lug(r, sx * cx, sy)})`);
  await Bun.write("/tmp/nb-m/lugs.nb", 'units("m")\n' + lines.join("\n") + "\n");
}
