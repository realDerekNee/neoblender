"""Re-run all frames of the three historical gate GOPs with their original binary."""

from job13 import b, measure, p, t, r, v, run12


def main():
    b.stock, b.r = v / "frozen", v
    assert b.digest(b.stock) == b.read(t / "freeze.json")["renderer"]
    rows = []
    with measure("cone-GOP-replay") as (fd, meter):
        for start in [100, 0, 220]:
            for packet, tag, slot in [(1, "cone-64", "native"), (4, "cone", "candidate")]:
                folder = r / "replay" / str(start) / str(packet)
                folder.mkdir(parents=True)
                batch, jobs = run12.raw(fd, v / "cone", folder, "take", 1920, 1080, start, 20, packet)
                assert run12.configuration(jobs[-1], packet)
                row = dict(first=start, packet=packet, jobs=jobs)
                b.save(folder / "jobs.json", row)
                rows.append(row)
    b.save(p / "cone-replay.json", dict(lock=meter, jobs=rows))


if __name__ == "__main__":
    main()
