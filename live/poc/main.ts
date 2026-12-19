import { connectLive, LiveView, Session, measure, replay, params } from "../client/live";

const view = new LiveView(document.getElementById("c") as HTMLCanvasElement, { theme: "dark" });
const sess = new Session();
const $ = (id: string) => document.getElementById(id)!;

sess.on((ev) => {
  if (ev.type === "reset") {
    $("lat").querySelectorAll("tr.r").forEach((r) => r.remove());
    $("img").innerHTML = "";
  }
  if (ev.type === "thought") $("thought").textContent = ev.text;
  if (ev.type === "step") {
    const h = ev.step.call.h;
    $("call").textContent = `${h.iface} · ${h.tool}\n${JSON.stringify(h.args, null, 1)}`;
    $("result").textContent = (h.ok ? "" : "ERROR\n") + (h.text ?? "");
    if (ev.step.call.imageUrl) $("img").innerHTML = `<img src="${ev.step.call.imageUrl}">`;
    view.show(sess, h.scene!, true);
    measure(view, ev.step.call, ev.step.call.blobs.byteLength, (l) => {
      const tr = document.createElement("tr");
      tr.className = "r";
      tr.innerHTML = [l.seq, l.tool, (l.bytes / 1024).toFixed(1), l.engine.toFixed(1), l.toRelay.toFixed(1), l.toBrowser.toFixed(1), l.draw.toFixed(1), l.total.toFixed(1)]
        .map((v) => `<td>${v}</td>`)
        .join("");
      $("lat").appendChild(tr);
    });
  }
});

if (params.get("rec")) replay(params.get("rec")!, (f) => sess.push(f));
else connectLive(`ws://${location.host}/ws`, (f) => sess.push(f), (s) => ($("state").textContent = s === "open" ? "live" : "reconnecting…"));
