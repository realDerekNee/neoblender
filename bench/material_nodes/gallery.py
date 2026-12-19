"""Run the public Blender download index sequentially, using bounded scratch space."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

import demo
import render
from gates import assess

CATALOG = Path(__file__).with_name("catalog.json")
ROOT = Path("target/gallery")
MIB = 1024 * 1024


def archive(src, work):
    if src.suffix == ".blend":
        return [src]
    entries = []

    def save(name, size, stream):
        leaf = Path(name)
        if leaf.is_absolute() or ".." in leaf.parts or not leaf.name:
            raise ValueError("unsafe archive path")
        if size + 512 * MIB > shutil.disk_usage(work).free:
            raise RuntimeError("insufficient scratch space to unpack " + name)
        out = work / leaf
        out.parent.mkdir(exist_ok=True, parents=True)
        with out.open("xb") as f:
            shutil.copyfileobj(stream, f)
        if leaf.suffix.lower() == ".blend" and not leaf.name.startswith("._"):
            entries.append((size, out))

    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            for f in z.infolist():
                if not f.is_dir():
                    with z.open(f) as file:
                        save(f.filename, f.file_size, file)
    else:
        with tarfile.open(src, "r|bz2") as tar:
            for f in tar:
                if f.isfile():
                    with tar.extractfile(f) as file:
                        save(f.name, f.size, file)
    if not entries:
        raise ValueError("no blend files")

    # A prop in lib/props/<name>/<name>.blend must not outrank a top-level
    # splash scene. Keep the other files visible in the archive inventory.
    def priority(entry):
        size, path = entry
        relative = path.relative_to(work)
        library = bool({"assets", "lib"} & set(relative.parts[:-1]))
        return (
            library,
            path.name != "main.blend",
            len(relative.parts),
            -size,
            str(relative),
        )

    return [path for _, path in sorted(entries, key=priority)]


def attempt(
    entry,
    target,
    name,
    height=128,
    samples=64,
    max_views=None,
    inventory=False,
    references=False,
):
    source = entry["url"]
    if not source.startswith("https://download.blender.org/"):
        raise ValueError("unrecognized source")
    d = target / name
    d.mkdir(parents=True, exist_ok=True)
    status = dict(**entry, files={}, samples=samples, height=height, inventory=inventory)
    try:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            folder = Path(tmp)
            f = folder / source.split("/")[-1]
            if entry["bytes"] + 512 * MIB > shutil.disk_usage(folder).free:
                raise RuntimeError("insufficient scratch space for download")
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--max-time",
                    "240",
                    "--retry",
                    "1",
                    "--max-filesize",
                    str(entry["bytes"]),
                    source,
                    "-o",
                    f,
                ],
                check=True,
            )
            if f.stat().st_size != entry["bytes"]:
                raise ValueError("unexpected byte count")
            with f.open("rb") as stream:
                status["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            blends = archive(f, folder)
            status["candidates"] = [str(x.relative_to(folder)) for x in blends]
            for i, blend in enumerate(blends[:max_views]):
                key = "view" + str(i)
                row = status["files"][key] = {"source": str(blend.relative_to(folder))}
                try:
                    if inventory:
                        view = d / key
                        view.mkdir(exist_ok=True)
                        cmd = [
                            demo.BLENDER,
                            "-b",
                            "--factory-startup",
                            "-Y",
                            "-t",
                            "2",
                            "--python-exit-code",
                            "1",
                            blend,
                            "-P",
                            demo.HERE / "external.py",
                            "--",
                            "inventory",
                            view,
                            "0",
                            "0",
                        ]
                        with (view / "inventory.log").open("w") as log:
                            subprocess.run(
                                cmd,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                timeout=50,
                                check=True,
                            )
                        info = json.loads((view / "inventory.json").read_text())
                        row["camera"] = info["camera"]
                        row["objects"] = info["objects"]
                        continue
                    demo.run(key, blend, d, height, samples, references_only=references)
                    if references:
                        row["references_only"] = True
                        (d / "status.json").write_text(json.dumps(status, indent=2))
                        continue
                    images, (value, noise, alt, _) = render.score(d / key)
                    row.update(
                        error=value,
                        noise=noise,
                        **assess(*images),
                        alternate=alt,
                    )
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    AssertionError,
                    KeyError,
                    subprocess.SubprocessError,
                ) as e:
                    row["error_message"] = str(e)[-1000:]
                (d / "status.json").write_text(json.dumps(status, indent=2))
    except (
        OSError,
        ValueError,
        RuntimeError,
        zipfile.BadZipFile,
        tarfile.TarError,
        subprocess.SubprocessError,
    ) as e:
        status["error_message"] = str(e)[-1000:]
    (d / "status.json").write_text(json.dumps(status, indent=2))
    print(
        name,
        source,
        status.get("error_message", ""),
        [(n, r.get("ratio", str(r.get("error_message", ""))[-85:])) for n, r in status["files"].items()],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--binary", type=Path, default=render.BINARY)
    parser.add_argument("--folder", default="run")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--max-views", type=int)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--inventory", action="store_true")
    stage.add_argument("--references-only", action="store_true")
    args = parser.parse_args()
    if min(args.samples, args.height) <= 0:
        parser.error("invalid render budget")
    render.BINARY = args.binary
    if args.references_only:
        os.environ["NB_UNTIMED_CPU"] = "1"
    if not args.references_only and not args.inventory:
        assert render.BINARY.is_file()
    catalogue = json.loads(CATALOG.read_text())
    ROOT.mkdir(exist_ok=True)
    dest = ROOT / ("preflight" if args.inventory else args.folder)
    for index in args.ids or range(len(catalogue)):
        name = f"d{index:03d}"
        if not args.retry and (dest / name / "status.json").is_file():
            continue
        if args.inventory and (ROOT / "run" / name / "status.json").exists():
            continue
        attempt(
            catalogue[index],
            dest,
            name,
            args.height,
            args.samples,
            args.max_views,
            args.inventory,
            args.references_only,
        )
