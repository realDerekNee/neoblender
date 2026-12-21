"""Time one executed Blender still. Preserve the exact Render Result for linear capture."""
import time


def timed_still(bpy, scene, path):
    # Some background builds skipped subsequent draws without write_still.
    # Reject a missing draw, a changed seed or a stale result instead of
    # timing a second save and estimating the cost of the first one.
    events = []
    expected = (scene.frame_current, scene.cycles.seed, scene.cycles.samples)

    def started(sc, *_):
        events.append(("start", sc.frame_current, sc.cycles.seed, sc.cycles.samples))

    def completed(sc, *_):
        events.append(("end", sc.frame_current, sc.cycles.seed, sc.cycles.samples))

    handlers = bpy.app.handlers
    handlers.render_init.append(started)
    handlers.render_complete.append(completed)
    try:
        t = time.perf_counter()
        result = bpy.ops.render.render()
        ms = (time.perf_counter() - t) * 1e3
    finally:
        handlers.render_init.remove(started)
        handlers.render_complete.remove(completed)
    if result != {"FINISHED"} or events != [("start", *expected), ("end", *expected)]:
        raise RuntimeError(f"invalid timed Cycles draw {result}, {events}, expected {expected}")
    if path:
        bpy.data.images["Render Result"].save_render(path, scene=scene)
    return ms
