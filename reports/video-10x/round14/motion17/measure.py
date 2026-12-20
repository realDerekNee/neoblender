"""Use the Mac mini's shared ticket gate and the exact integrated R11 environment."""

import os
import subprocess as sp
import sys
from prepare import audit, docs, integrated, private


def main(tags):
    sys.path.insert(0, str(docs.parent))
    import run14

    run14.common.p = docs
    b = run14.b
    for tag in tags:
        assert not (docs / tag).exists()
        assert (private / tag / ".audit/motion.json").read_bytes() == (docs / "motion.json").read_bytes()
    jobs = []
    with run14.ticket("motion17-" + "-".join(tags)) as (fd, ticket):
        for tag in tags:
            work = private / tag / ".audit"
            exe = work / "video-10x-motion"
            for radius in (16, 0):
                dest = docs / tag / f"radius{radius}"
                dest.mkdir(parents=True)
                args = dict(
                    NB_PHYSICS_REFERENCE="1",
                    PHYS_SPEC=f"{radius},queue1",
                    NB_VIDEO_DENOISE="temporal",
                    NB_VIDEO_RGB="1",
                    NB_ANIM_TRANSPORT_TIMINGS="1",
                    NB_ANIM_TRANSPORT_RIGID="1",
                )
                env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_"))}
                job = sp.run(
                    [exe, work / "motion.json", dest],
                    env={**env, **args},
                    capture_output=True,
                    text=True,
                    pass_fds=(fd,),
                    timeout=40,
                )
                (dest / "log.txt").write_text(job.stdout + job.stderr)
                job.check_returncode()
                assert "used_gpu: true" in job.stdout and "cpu_frames: 0" in job.stdout
                raw = {k: dest / (k + ".rgba") for k in ("reference", "still", "candidate")}
                assert all(f.stat().st_size == 17 * 128 * 192 * 4 for f in raw.values())
                jobs.append(
                    dict(
                        branch=tag,
                        revision=exe.with_suffix(".sha").read_text().strip(),
                        probe=b.digest(exe),
                        radius=radius,
                        flags=args,
                        sha={name: b.digest(f) for name, f in raw.items()},
                    )
                )
                print(tag, radius, "17 frames", flush=True)
    b.save(
        docs / ("receipt-" + "-".join(tags) + ".json"),
        dict(lease=ticket, source=audit, scorer=integrated, scene=b.digest(docs / "motion.json"), jobs=jobs),
    )


if __name__ == "__main__":
    main(sys.argv[1:])
