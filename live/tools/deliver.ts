// Stills (light, dark, phone), a 30 s build video and a contact sheet for each direction.
//   bun tools/deliver.ts <outdir> [only]
import { openPage, sleep } from "./cdp";
import { $ } from "bun";

const out = process.argv[2];
const only = process.argv[3];
const B = "http://127.0.0.1:7788/directions";
type Still = { theme: "light" | "dark"; q: string; phone?: boolean; wait?: number };
const DIRS: Record<string, { slug: string; stills: Record<string, Still>; video: { theme: "light" | "dark" } }> = {
  "A-darkroom": {
    slug: "darkroom",
    stills: { dark: { theme: "dark", q: "step=31&hold=0.85" }, light: { theme: "light", q: "step=31&hold=0.85" }, phone: { theme: "dark", q: "step=21&hold=0.45", phone: true } },
    video: { theme: "dark" },
  },
  "B-drawing": {
    slug: "drawing",
    stills: { light: { theme: "light", q: "step=11&hold=0.8" }, dark: { theme: "dark", q: "step=7&hold=0.5" }, phone: { theme: "light", q: "step=11&hold=0.8", phone: true } },
    video: { theme: "light" },
  },
  "C-assembly": {
    slug: "assembly",
    stills: { light: { theme: "light", q: "step=5&hold=0.8" }, dark: { theme: "dark", q: "step=7&hold=0.85" }, phone: { theme: "light", q: "step=7&hold=0.85", phone: true } },
    video: { theme: "dark" },
  },
};
await $`mkdir -p ${out}`;
for (const [name, d] of Object.entries(DIRS)) {
  if (only && !name.includes(only)) continue;
  for (const [kind, s] of Object.entries(d.stills)) {
    // A GPU reset elsewhere on the machine can cost a page its WebGL context: take it again.
    for (let attempt = 0; attempt < 4; attempt++) {
      const p = await openPage();
      await p.go(`${B}/${d.slug}/?theme=${s.theme}&${s.q}`, s.phone ? { w: 390, h: 844, dpr: 3, mobile: true } : { w: 1440, h: 900, dpr: 2 });
      // On a busy GPU the replay can take seconds to reach the held step: wait for it, then let the camera settle.
      const want = Number(/step=(\d+)/.exec(s.q)?.[1] ?? 0);
      for (let t = 0; t < 40 && want; t++) {
        if ((await p.eval(`globalThis.__nb?.sess.steps.length ?? 0`)) >= want) break;
        await sleep(500);
      }
      await sleep(s.wait ?? 4500);
      const lost = p.errors.some((e) => /WebGL context|context lost|CONTEXT_LOST/i.test(e));
      if (!lost) await p.shot(`${out}/${name}-${kind}.png`);
      await p.close();
      if (!lost) break;
      console.log(name, kind, "WebGL lost, retrying");
      await sleep(6000);
    }
    await $`sips -s format jpeg -s formatOptions 90 ${out}/${name}-${kind}.png --out ${out}/${name}-${kind}.jpg`.quiet();
    await $`rm ${out}/${name}-${kind}.png`;
    console.log("still", name, kind);
  }
  if (!process.env.NO_VIDEO) {
    await $`bun ${import.meta.dir}/record-vt.ts ${`${B}/${d.slug}/?theme=${d.video.theme}&speed=${d.slug === "darkroom" ? 1 : 1.3}&once=1`} ${out}/${name}-video 30`;
    await $`mv ${out}/${name}-video-sheet.jpg ${out}/${name}-sheet.jpg`;
  }
}
