#!/usr/bin/env python3
"""bench/mac_vs_cycles.py on the studio product scenes (shot presets): NeoBlender (Metal) vs Blender Cycles (Metal),
same protocol (each renderer against its own converged reference; fastest configuration per quality tier).

    python3 bench/studio/scenes.py OUT/scenes
    python3 bench/studio/bench_studio.py --scenes-dir OUT/scenes --out OUT/eq --stages export,ref,nbref,nb,cycles,report
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import mac_vs_cycles as m  # noqa: E402
import nvidia_vs_cycles as nv  # noqa: E402

SHOTS = {"phone_dark": ("phone", "hero_dark"), "perfume_glass": ("perfume", "glass_dark"),
         "speaker_light": ("speaker", "float_light")}


def main():
    argv = sys.argv[1:]
    sd = Path(argv[argv.index("--scenes-dir") + 1])
    del argv[argv.index("--scenes-dir"):argv.index("--scenes-dir") + 2]
    stills = {}
    for name, (scene, preset) in SHOTS.items():
        subject = (sd / f"{scene}.subject").read_text().strip()
        p = sd / f"{name}.nb"
        p.write_text((sd / f"{scene}.base.nb").read_text() + f'shot("{preset}", subject={subject})\n')
        stills[name] = str(p)
    m.STILLS = stills
    nv.STILLS = stills
    if "--scenes" not in argv:
        argv += ["--scenes", ",".join(stills)]
    sys.argv = [sys.argv[0]] + argv
    m.main()


if __name__ == "__main__":
    main()
