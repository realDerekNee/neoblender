"""Run unmodified library suite and opt-in hardware tests in separate short leases."""

import sys
from slot import dispatch, base


def run(tag, mode):
    d = base / tag
    exe = next(d.glob("neoblender_render-*"))
    log = d / (mode + "-tests.log")
    args = [exe, "--test-threads=2"]
    opts = dict(DENOISE="0", RAYON_NUM_THREADS="2")
    if mode == "capped":
        args += ["pathtracer::volume::tests::forward_"]
        opts["NB_CLAMP_INDIRECT"] = "1"
    elif mode != "normal":
        assert mode in ("metal", "cpu")
        args = [exe, "--ignored", "--nocapture", "--test-threads=1", "terminal_light_follows_clamp_preset"]
        opts.update(NB_PHYSICS_REFERENCE="1", NB_DUMP_AOV=str(d / "terminal"))
        if mode == "metal":
            args.append("core_metal_focus")
            opts["NB_FOG_TEST_METAL"] = "1"
    out, _ = dispatch(args, log, test=True, **opts)
    assert "test result: ok." in out
    if mode == "capped":
        assert "4 passed" in out
    if mode == "metal":
        assert "3 passed" in out and "EMITTER false true" in out
    print(mode, out[-460:], flush=True)


if __name__ == "__main__":
    for mode in sys.argv[2:]:
        run(sys.argv[1], mode)
