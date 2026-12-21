from factorial import group
from plates import plates
from run12 import bins, root, proof, ticket
import sys


def verify(run):
    for name, tests, env in [
        ("volume-unit", ["pathtracer::volume::"], {}),
        ("transport-unit", ["pathtracer::transport::", "glass_split_routes_first_interface"], {}),
        (
            "furnace",
            ["--ignored", "physics_reference_tests"],
            dict(NB_RENDER_CORE=1, NB_WAVEFRONT=1, NB_PHYSICS_REFERENCE=1, DENOISE=0),
        ),
    ]:
        z = proof / name
        env.update(RAYON_NUM_THREADS="2")
        lines = run(
            name,
            [bins / "amounts" / "test-core", "--test-threads=1", *tests],
            z.with_suffix(".out"),
            z.with_suffix(".err"),
            env,
            test=True,
            limit=55,
        )
        assert "test result: ok." in lines and "ok. 0 passed" not in lines
        if name == "furnace":
            assert "ok. 9 passed" in lines


def materialize(run):
    plates(run)
    verify(run)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        with ticket("check-math", 100) as run:
            verify(run)
    else:
        for k in sys.argv[1:]:
            seed = int(k)
            modes = [f"trial{i}" for i in range(5)]
            group(
                [(16, seed, modes), (36, seed, modes)],
                "ab" + k,
                "variants",
                materialize if seed == 0 else None,
            )
