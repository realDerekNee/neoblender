"""Independent multi-emitter development fixtures. No blind scenes, entropy or timings."""
import math
import random
from fixtures import scene, mat, lamp, block, quad, plane

SEEDS = [3821, 7057, 21643]
TRUTH = [53533, 81131]


def recipes():
    for n in (12, 19, 36, 71, 131):
        rng = random.Random(2461 + 11 * n)
        u = rng.uniform
        lights = []
        for j in range(n):
            phi = 2 * math.pi * (j * .61803398875 % 1)
            radius = u(.45, 3.3)
            x, y = math.cos(phi) * radius, math.sin(phi) * radius
            z = u(1.65, 3.9) if n != 36 else 2.6
            side = u(.07, .29) if n != 71 else u(.03, .75)
            light = lamp(x, y, z, side, 36 / n * u(.2, 1.8))
            light.update(id=f'panel{j}', color=[u(.06, 1) for _ in range(3)])
            lights.append(light)
        objects = dict(floor=plane(0, mat(.56), -6, 6, -6, 6),
                       rear=quad([[-5,2.1,0],[5,2.1,0],[5,2.1,4],[-5,2.1,4]], mat([.35,.62,.78])))
        if n != 19:
            for i in range(5):
                x = -.95 + i * .51
                y = .38 if i % 2 else -.39
                objects[f'box{i}'] = block(x-.17, y-.23, 0, x+.17, y+.23, u(.28,1.53),
                                             mat([u(.15,.82) for _ in range(3)]))
        yield f'panels{n:03d}', scene(objects, lights, .025, 128, 72, 128, 40,
                                      (.93,-5.25,1.5), (0.,0.,.8), (0.,0.,1.))


def cases(truth=False):
    return {f'{name}_{i}':dict(c, seed=s, spp=1024 if truth else 128)
            for name,c in recipes() for i,s in enumerate(TRUTH if truth else SEEDS)}
