// Direction C · Film: the build as a story told in steps. Every step leaves a frame on the strip; any frame
// takes the scene back to that moment; the path-traced render is the cover.
import { startApp, typeInto, highlightDsl } from "../../client/app";
import { callTitle, callOp, type Step } from "../../client/live";

const $ = (id: string) => document.getElementById(id)!;
const strip = $("strip");
const cover = $("cover");
let lapse: number | null = null;
let nextThought = "";

const app = startApp($("c") as HTMLCanvasElement, {
  onLive(s) {
    $("live").querySelector("span")!.textContent = s === "live" ? "Live" : s === "replay" ? "Replay" : "Offline";
  },
  onTask(text) {
    typeInto($("headline"), text);
  },
  onThought(text) {
    nextThought = text;
    // While the agent thinks, the page shows what it is about to do.
    if (app.following) {
      $("next").classList.add("on");
      typeInto($("nexttext"), text);
    }
  },
  onStep(step) {
    $("next").classList.remove("on");
    addTile(step);
    if (step.call.imageUrl && step.call.h.tool === "nb_render") setTimeout(() => app.following && showCover(step), 700);
  },
  onShow(i, step) {
    page(step);
    capture(i);
    strip.querySelectorAll(".tile").forEach((t, j) => t.classList.toggle("cur", j === i));
    strip.querySelectorAll(".tile")[i]?.scrollIntoView({ inline: "nearest", behavior: "smooth", block: "nearest" });
    if (!(step.call.h.tool === "nb_render")) cover.classList.remove("on");
    else showCover(step);
  },
  onDone() {
    const st = app.sess.steps[app.shown];
    if (st) page(st);
  },
  onReset() {
    strip.innerHTML = "";
    cover.classList.remove("on");
  },
}, { theme: "light", edgeColor: 0xec5229 });
app.view.pad = 1.5;
app.view.bias = 0.02;
app.view.autoRotate = 0.0004;

function page(step: Step) {
  const h = step.call.h;
  $("num").textContent = String(step.index).padStart(2, "0");
  // The total is known once the agent is done; while it works, the count is open.
  $("of").textContent = app.sess.done || !app.following ? `/ ${String(app.sess.steps.length).padStart(2, "0")}` : "";
  typeInto($("headline"), step.thought ?? callTitle(h), 40);
  const op = h.tool === "nb_eval" && !h.args?.preview ? (h.args?.code ?? "").replace(/^units\("m"\)\n/, "") : callOp(h);
  $("op").innerHTML = highlightDsl(op);
  const ms = h.t_emit - (h.t_call ?? h.t_emit);
  const kb = step.call.blobs.byteLength / 1024;
  const tris = (h.text?.match(/tris=(\d+)/) ?? [])[1];
  $("meta").innerHTML = `<span>Engine<b>${ms < 1 ? "<1" : ms.toFixed(0)} ms</b></span><span>Sent<b>${kb.toFixed(1)} KB</b></span>${tris ? `<span>Triangles<b>${Number(tris).toLocaleString()}</b></span>` : ""}<span>Parts<b>${h.scene!.objects.length}</b></span>`;
}

function addTile(step: Step) {
  const b = document.createElement("button");
  b.className = "tile new";
  const h = step.call.h;
  if (h.tool === "nb_render") b.classList.add("pt");
  b.innerHTML = `<div class="im"></div><div class="lb"><span>${String(step.index).padStart(2, "0")}</span><span>${h.tool === "nb_render" ? "Cover" : callTitle(h)}</span></div>`;
  b.onclick = () => {
    stopLapse();
    app.goTo(step.index - 1);
  };
  strip.appendChild(b);
  const im = b.querySelector(".im") as HTMLElement;
  if (step.call.imageUrl) im.style.backgroundImage = `url(${step.call.imageUrl})`;
  setTimeout(() => b.classList.remove("new"), 800);
}

/** The strip frame for a step, taken from the view the first time it shows that step (after the part grows in). */
function capture(i: number) {
  const im = strip.querySelectorAll(".tile")[i]?.querySelector(".im") as HTMLElement | undefined;
  if (!im || im.style.backgroundImage) return;
  const held = new URLSearchParams(location.search).has("step");
  if (held) im.style.backgroundImage = `url(${app.view.snapshot(360, 0.62, "--tile")})`;
  else setTimeout(() => app.shown === i && !im.style.backgroundImage && (im.style.backgroundImage = `url(${app.view.snapshot(360, 0.62, "--tile")})`), 1150);
}

function showCover(step: Step) {
  (cover.querySelector("img") as HTMLImageElement).src = step.call.imageUrl!;
  cover.classList.add("on");
}

function stopLapse() {
  if (lapse !== null) clearInterval(lapse);
  lapse = null;
}
$("lapse").onclick = () => {
  stopLapse();
  let i = 0;
  app.goTo(0);
  lapse = window.setInterval(() => {
    i++;
    if (i >= app.sess.steps.length) return stopLapse();
    app.goTo(i);
  }, 650);
};
$("theme").onclick = () => app.setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
void nextThought;
