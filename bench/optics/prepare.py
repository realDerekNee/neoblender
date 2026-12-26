#!/usr/bin/env python3
"""Recreate the five static BVH inputs from the published scene sources."""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
# Exact static camera settings for the workbench posters. Retain the
# decimal text so that repeated runs also reproduce source hashes.
STILLS = {
    'relay': (
        "# neoblender eval relay.nb --device cpu -W 1280 -H 800 -s 96 --seed 120 --look agx-punchy --exposure 0.35 --pathtrace relay.png\n# NeoBlender · Relay / Editable still from examples/09_relay.nb",
        'cam("macro",pos=(-5.189413185121438,-445,265),target=(0,-6,15),lens=66.96678765810495,dof_fstop=2.7449953432436343,dof_focus=506.80260778356484)',
    ),
    'amber': (
        "# neoblender eval amber.nb --device cpu -W 1280 -H 800 -s 96 --seed 120 --look agx-punchy --exposure 0.35 --pathtrace amber.png\n# NeoBlender · Amber / Saddle leather still adapted from examples/08_amber.nb\n# Poster camera sampled at frame 24.75.",
        'cam("still",pos=(1.2232516796875001,-6.0298344140625,2.7425083593750004),target=(.045,-.21,.77),lens=58.094416015625)',
    ),
    'zephyr': (
        "# neoblender eval zephyr.nb --device cpu -W 1280 -H 800 -s 96 --seed 120 --look agx-punchy --exposure 0.35 --pathtrace zephyr.png\n# NeoBlender · Zephyr / Editable still from examples/07_zephyr.nb\n# Poster camera and rotor sampled at frame 15.25.",
        'cam("portrait",pos=(-2.2666373451477857,-6.532755384770718,2.7599356540815587),target=(0,0,1.29),lens=46.8048169849537)',
    ),
}


def prepare(dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name, (header, camera) in STILLS.items():
        source = ROOT / 'examples' / 'optics' / (name + '-motion.nb')
        shutil.copyfile(source, dest / source.name)
        motion = source.read_text(encoding='utf-8')
        scene = motion[motion.index('units("'):motion.index('\ncam("')]
        if name == 'zephyr':
            # Sample the animated spindle at frame 15.25 (19 - 20 * t).
            scene = scene.replace('rot=(0,19,0))', 'rot=(0,-286,0))')
            scene = scene[:scene.index('# 80 rpm')] + scene[scene.index('wire = tube'):]
        (dest / (name + '.nb')).write_text(header + '\n' + scene + '\n' + camera + '\n', encoding='utf-8')

    shutil.copyfile(ROOT / 'docs/images/readme/scenes/interior.nb', dest / 'interior.nb')
    with (dest / 'garden.nb').open('wb') as out:
        subprocess.run([sys.executable, Path(__file__).with_name('generate_garden.py')], stdout=out, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    prepare(parser.parse_args().dest)
