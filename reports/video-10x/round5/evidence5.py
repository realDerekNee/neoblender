"""Package the exact one-frame encodes and five independent originals for offline review."""

import json
from zipfile import ZipFile
from capture5 import here, root, tmp, sha


def bundle():
    old = root / ".experiment/r4"
    folders = json.loads((here.parent / "round4/blind-audit.json").read_text())["ref_folders"]
    with ZipFile(here / "evidence.zip", "w") as z:
        for path in sorted(here.glob("*.jsonl")):
            for line in path.read_text().splitlines():
                r = json.loads(line)
                if r["errors"]:
                    continue
                src = tmp / path.stem / r["name"]
                assert sha(src) == r["sha256"]
                z.write(src, path.stem + "/" + r["name"])
        for i in [16, 103, 229]:
            z.write(root / f".experiment/r2/classroom-ref256/{i:03}.png", f"ref/classroom-{i:03}.png")
        for i in [16, 201]:
            folder = folders.get(str(i))
            src = old / "audit-stock" / folder if folder else old / "blind-ref256"
            z.write(src / f"{i:03}.png", f"ref/blind-{i:03}.png")


if __name__ == "__main__":
    bundle()
