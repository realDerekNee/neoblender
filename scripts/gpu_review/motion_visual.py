"""Finish only the two unstarted arms after an external encoder invalidated CPU timing."""
import json
from pathlib import Path
import re
import shutil
import sys

from motion import (HERE, MINIMUM, N, STUDIO, DiskFloor, check, clean_env, digest, render, review,
                    studio_fifo, verify, write)


def main(root, binaries):
    root, binaries = Path(root).resolve(), Path(binaries).resolve()
    out = root.with_name(root.name + "-visual")
    old = json.loads((root / "result.json").read_text())
    old_ticket = root / "tickets/motion_zoom-cpu"
    receipt = json.loads((old_ticket / "lease.json").read_text())
    command, = receipt["commands"]
    check(old["scene"] == "zoom" and not old["clips"] and not receipt["valid"] and not receipt["device"]
          and not receipt["events"] and receipt["error"] == "external render, encode or compilation in lease"
          and not receipt.get("watchdog") and command["rc"] == 0 and receipt["competitors"]
          and all(tool == "ffmpeg" for _, tool in receipt["competitors"])
          and old["scene_sha256"] == digest(root / "motion_zoom.nb") == digest(HERE / "motion_zoom.nb")
          and digest(old_ticket / "native.log") == receipt["files"]["native.log"], "invalid CPU source")
    workers = {key: binaries / key / "neoblender" for key in ("main", "candidate")}
    check(old["binaries"] == {key: digest(path) for key, path in workers.items()}
          and command["argv"][0] == str(workers["main"]), "different worker")
    for worker in workers.values():
        raw = worker.read_bytes()
        check(all(flag in raw for flag in (b"NB_REVIEW_GUARD_MS", b"NB_REVIEW_COMMANDS",
                                           b"NB_REVIEW_DEVICE", b"NB_REVIEW_LIMIT")), "missing guard")
    cpu = verify((old_ticket / "native.log").read_text(), True)
    check(shutil.disk_usage(root).free >= MINIMUM, "below disk floor")
    out.mkdir()
    target = out / "cpu"
    target.mkdir()
    report = dict(scene="zoom", status="pending", visual_only=True, source=str(root),
                  scene_sha256=old["scene_sha256"], binaries=old["binaries"], clips={})
    queue = studio_fifo(STUDIO).Queue(out, minimum=MINIMUM)
    try:
        scene = out / "motion_zoom.nb"
        shutil.copyfile(root / scene.name, scene)
        video = root / "cpu/shot.mp4"
        ffmpeg = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
        with queue.take("zoom-cpu-decode") as ticket:
            ticket.memory = DiskFloor(queue, ticket.path)
            try:
                log = ticket.call("decode", [ffmpeg, "-nostdin", "-hide_banner", "-hwaccel", "none",
                                  "-i", video, "-map", "0:v:0", "-fps_mode", "passthrough",
                                  "-pix_fmt", "rgb24", "-start_number", "0", target / "%02d.png"], clean_env())
                check(re.search(r"Video: h264[^\n]*\bgbrp\b", log), "expected RGB H.264")
            finally:
                ticket.memory = None
        frames = [target / f"{i:02d}.png" for i in range(N)]
        check(sorted(target.glob("*.png")) == frames, "CPU frame count")
        cpu.update(video_sha256=digest(video), frame_sha256=[digest(p) for p in frames], timing_excluded=True)
        report["clips"]["cpu"] = cpu
        for role in ("main", "candidate"):
            report["clips"][role] = render(queue, scene, role, workers[role], out, ffmpeg)
            check(report["clips"][role]["registry"] == cpu["registry"], "different device")
            write(out / "result.json", report)
        report.update(residual_display_rgb8=review(out, "zoom"), status="needs_manual_review")
    except BaseException as exc:
        report.update(status="stopped", error=str(exc))
        raise
    finally:
        write(out / "result.json", report)


if __name__ == "__main__":
    main(*sys.argv[1:])
