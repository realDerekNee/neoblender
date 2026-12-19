// Stills of the three directions: light, dark and phone width.   bun tools/shoot.ts <outdir> [name-filter]
import { openPage, sleep } from "./cdp";
const out = process.argv[2] ?? "/tmp/nb-live-shots";
const only = process.argv[3];
const B = "http://127.0.0.1:7788/directions";
const desk = { w: 1440, h: 900, dpr: 2 };
const phone = { w: 390, h: 844, dpr: 3, mobile: true };
type Shot = { name: string; url: string; v: typeof desk | typeof phone; wait: number; act?: (p: Awaited<ReturnType<typeof openPage>>) => Promise<void> };
const shots: Shot[] = [
  { name: "A-stage-dark", url: `${B}/stage/?theme=dark&step=3&grow=0.62`, v: desk, wait: 2600 },
  { name: "A-stage-light", url: `${B}/stage/?theme=light&step=7`, v: desk, wait: 2600 },
  { name: "A-stage-phone", url: `${B}/stage/?theme=dark&step=10`, v: phone, wait: 2600 },
  { name: "A-stage-render", url: `${B}/stage/?theme=dark&step=13`, v: desk, wait: 3200 },
  {
    name: "B-studio-light", url: `${B}/studio/?theme=light&step=8`, v: desk, wait: 2400,
    act: async (p) => {
      // Pick the label, then say something about it.
      await p.eval(`__pick('label')`);
      await sleep(300);
      await p.eval(`(() => { const i = document.getElementById('say'); i.value = 'Make the label a deep green'; document.getElementById('composer').requestSubmit(); setTimeout(() => __pick('label'), 50); })()`);
      await sleep(700);
    },
  },
  { name: "B-studio-dark", url: `${B}/studio/?theme=dark&step=13`, v: desk, wait: 3400 },
  { name: "B-studio-phone", url: `${B}/studio/?theme=light&step=10`, v: phone, wait: 2400 },
  { name: "C-film-light", url: `${B}/film/?theme=light&step=10`, v: desk, wait: 2600 },
  { name: "C-film-dark", url: `${B}/film/?theme=dark&step=13`, v: desk, wait: 3600 },
  { name: "C-film-phone", url: `${B}/film/?theme=light&step=6`, v: phone, wait: 2600 },
];
await Bun.$`mkdir -p ${out}`;
for (const s of shots) {
  if (only && !s.name.includes(only)) continue;
  const p = await openPage();
  await p.go(s.url, s.v);
  await sleep(s.wait);
  if (s.act) await s.act(p);
  await p.shot(`${out}/${s.name}.png`);
  await p.close();
  console.log("shot", s.name);
}
