"""Fresh Cycles runs with OIDN and adaptive sampling. Preserve the R8 product settings."""

from run9 import base, align, order
import ladder, sys

assert ladder.directory == base / "ladder" and not ladder.product
queue = []
for arg in sys.argv[1:]:
    scene, cap, threshold, *chosen = arg.split(",")
    align(scene)
    queue.extend((scene, i, int(cap), int(threshold)) for i in (list(map(int, chosen)) or order))
ladder.run(queue)
