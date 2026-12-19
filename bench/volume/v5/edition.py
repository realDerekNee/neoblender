"""The density-grid update applies to stage only. Preserve all first-edition ledgers."""

import os
from pathlib import Path

current = os.getenv("NB_VOLUME_EDITION", "film")
if current not in ("edition", "film"):
    raise ValueError(current)

if __name__ == "__main__":
    import sys, subprocess
    from references import base, v
    from formats import save, take

    folder = base / "edition"
    for arg in sys.argv[1:]:
        if arg == "build":
            assert not folder.exists()
            subprocess.run([sys.executable, v / "build.py", "lib", "release", "fastlib", "check"], check=True)
            save("edition")
            for n in ["phone", "perfume", "crescent", "lantern", "kite", "rose_feet"]:
                (folder / n).symlink_to(Path("..") / "film" / n, target_is_directory=True)
        elif arg == "frames":
            take("edition", ["stage"])
        elif arg == "all":
            take("edition", ["stage"], True)
        else:
            raise ValueError(arg)
