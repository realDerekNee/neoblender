// Minimal CDP driver for a private headless Chrome (started with --remote-debugging-port), for stills and
// latency runs. Usage from other scripts: const p = await openPage(port); await p.go(url, {w,h,dpr,mobile}); ...
export async function openPage(port = 9871) {
  const t = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
  const ws = new WebSocket(t.webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0;
  const waits = new Map<number, (v: any) => void>();
  const errors: string[] = [];
  const handlers = new Map<string, ((p: any) => void)[]>();
  ws.onmessage = (e) => {
    const m = JSON.parse(String(e.data));
    if (m.method) for (const h of handlers.get(m.method) ?? []) h(m.params);
    if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails?.exception?.description ?? m.params.exceptionDetails?.text);
    if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errors.push(m.params.args.map((a: any) => a.value ?? a.description).join(" "));
    if (m.id && waits.has(m.id)) {
      waits.get(m.id)!(m);
      waits.delete(m.id);
    }
  };
  const send = (method: string, params: any = {}) =>
    new Promise<any>((r) => {
      const i = ++id;
      waits.set(i, r);
      ws.send(JSON.stringify({ id: i, method, params }));
    });
  await send("Page.enable");
  await send("Runtime.enable");
  return {
    errors,
    send,
    on(method: string, fn: (p: any) => void) {
      handlers.set(method, [...(handlers.get(method) ?? []), fn]);
    },
    async go(url: string, v: { w: number; h: number; dpr?: number; mobile?: boolean; dark?: boolean }) {
      await send("Emulation.setDeviceMetricsOverride", { width: v.w, height: v.h, deviceScaleFactor: v.dpr ?? 2, mobile: !!v.mobile });
      await send("Emulation.setTouchEmulationEnabled", { enabled: !!v.mobile });
      await send("Page.navigate", { url });
    },
    async eval<T = any>(expr: string): Promise<T> {
      const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
      return r.result?.result?.value;
    },
    async shot(path: string) {
      const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
      await Bun.write(path, Buffer.from(r.result.data, "base64"));
    },
    async click(x: number, y: number) {
      for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount: 1 });
    },
    close: () => fetch(`http://127.0.0.1:${port}/json/close/${t.id}`),
  };
}
export const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
