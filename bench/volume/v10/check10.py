"""Verify authored settings and render tests in separate leases."""

from film10 import *
import regression

regression.base = base
no_switches()
if __name__ == "__main__":
    release = sys.argv[1]
    for name in sys.argv[2:]:
        if name == "settings":
            value, _ = slot.dispatch(
                [
                    slot.lease.blender,
                    "-b",
                    "--factory-startup",
                    "-Y",
                    "-t",
                    "2",
                    "--python-exit-code",
                    "1",
                    "--python",
                    Path(__file__).with_name("rna10.py"),
                    "--",
                    base / "rna",
                ],
                base / "rna.log",
                min_disk=5,
                NB_BENCH_MIN_DISK_MIB="4096",
            )
            assert "R8 six volume overrides OK" in value
            for x in ("stage", "phone", "perfume", "crescent"):
                print(get_scene(x))
        elif name == "furnace":
            exe = next((base / release).glob("neoblender_render-*"))
            log = base / release / "furnace.log"
            out, _ = slot.dispatch(
                [exe, "--ignored", "--test-threads=2", "physics_reference_tests"],
                log,
                test=True,
                NB_PHYSICS_REFERENCE="1",
                RAYON_NUM_THREADS="2",
                DENOISE="0",
            )
            assert "test result: ok. 9 passed" in out
            print(out[-165:])
        elif name in ("normal", "metal"):
            regression.run(release, name)
        else:
            raise ValueError(name)
