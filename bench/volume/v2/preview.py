from products import shot
from lease import run, root, examples
import sys

tag = sys.argv[1]
folder = root / tag
folder.mkdir(parents=True, exist_ok=True)
args = []
for name in sys.argv[2:]:
    p = folder / (name + ".nb")
    p.write_text(shot(name, 35 / 59))
    args.append(p)
print(run([examples / "volume_frames", 1920, 24, *args], folder / "log.txt"))
