// Assemble live/worker/site for neoblender.flowith.io: the darkroom page at the root, its bundle, and the two
// recordings. The page's relative paths (../../dist, ../../recordings) resolve to the root there.
//   bun build.ts
import { $ } from "bun";
import { cpSync, mkdirSync, rmSync } from "node:fs";

const live = new URL("..", import.meta.url).pathname;
const site = new URL("./site/", import.meta.url).pathname;
await $`bun build ${live}directions/darkroom/main.ts --outfile ${live}dist/directions/darkroom.js --target browser --minify`.quiet();
rmSync(site, { recursive: true, force: true });
mkdirSync(`${site}dist/directions`, { recursive: true });
mkdirSync(`${site}recordings`, { recursive: true });
cpSync(`${live}directions/darkroom/index.html`, `${site}index.html`);
cpSync(`${live}dist/directions/darkroom.js`, `${site}dist/directions/darkroom.js`);
for (const r of ["duo.nbl", "real.nbl"]) cpSync(`${live}recordings/${r}`, `${site}recordings/${r}`);
console.log((await $`du -sh ${site}`.text()).trim());
