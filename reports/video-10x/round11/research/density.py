"""Additional diagnostics on the earlier inputs only, keeping the same sensor layout."""

from probe import b, r, case, here, shots, master
import json


def execute():
    directory = r / "density-run"
    directory.mkdir()
    initial = b.read(here / "probes.json")
    rows = {}
    with master("development-light-budget") as (fd, meter):
        for k in shots:
            d = case(k)
            jobset = rows[k] = {}
            record = initial["cases"][k]
            assert all(b.digest(d / name) == h for name, h in record["inputs"].items())
            for tag in ["double", "deep", "both"]:
                folder = directory / k / tag
                folder.mkdir(parents=True)
                dest = folder / "one.rgba"
                print(k, tag, flush=True)
                job, lines = b.run(
                    fd,
                    [r / "density", d, "1920", "1080", "4", "roll", "0", "240", dest],
                    folder / "driver.log",
                    NB_ANIM_TRANSPORT="16,queue1",
                    NB_ANIM_SHOT_SPAN="111,1",
                    NB_ANIM_TRANSPORT_TIMINGS="1",
                    NB_ANIM_TRANSPORT_RIGID="1",
                    NB_ANIM_TRANSPORT_RETRY="1",
                    NB_TEST_R11_PATHS=tag,
                )
                job.update(valid=False)
                jobset[tag] = job
                if not job["code"]:
                    z = json.loads(next(x[10:] for x in lines if x.startswith("transport ")))
                    assert z["radius"] == 16 and len(z["bins"]) == 33 and z["start"] == 95
                    assert z["outputs"][0]["frame"] == 111 and dest.stat().st_size == b.N
                    caps = [x for x in lines if x.startswith("diagnostic_cap ")]
                    job.update(
                        valid=True,
                        hash=b.digest(dest),
                        paths_per_pixel=z["bins"][16][3] / 1920 / 1080,
                        cap=caps,
                        seconds_paths=sum(z["path_seconds"]),
                        slots=len(z["bins"]),
                        slot_retries=[x for x in lines if x.startswith("slot_retry ")],
                    )
                    job["rate_ratio"] = (
                        job["paths_per_pixel"] / record["variants"]["standard"]["paths_per_pixel"]
                    )
                    print("recorded", job["rate_ratio"], caps, flush=True)
                b.save(directory / "progress.json", rows)
    b.save(here / "density.json", dict(meter=meter, cases=rows, binary=b.digest(r / "density")))


if __name__ == "__main__":
    execute()
