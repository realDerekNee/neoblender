"""Independent, held-out pairs. Never import the candidate or select a tier here."""

from bench import exact, inputs, p, r, exclusive, save, digest, stock, read
import sys
import shutil

starts = [16, 30, 59, 76, 103, 134, 146, 187, 201, 229]


def render(key):
    d, hashes = inputs(key)
    folder = r / (key + "-ref256")
    folder.mkdir(exist_ok=True)
    out = p / (key + "-ref256.json")
    assert not out.exists()
    rows = []
    for start in starts:
        work = folder / str(start)
        done = work / "done.json"
        if done.exists():
            row = read(done)
            assert row["stock"] == digest(stock) and row["inputs"] == hashes
        else:
            work.mkdir()
            jobs = []
            with exclusive(key + "-truth-" + str(start)) as (fd, meter):
                frames = exact(fd, d, work, start, 2, jobs, ref=True)
                for f in frames:
                    shutil.copyfile(f, folder / f.name)
            row = dict(
                first=start,
                stock=digest(stock),
                inputs=hashes,
                jobs=jobs,
                meter=meter,
                hashes={x.name: digest(x) for x in frames},
            )
            save(done, row)
        assert all(digest(folder / name) == v for name, v in row["hashes"].items())
        rows.append(row)
    save(out, rows)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        render(name)
