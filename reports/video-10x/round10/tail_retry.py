"""One postmortem on the OLD washer. Leaves every original decision and film intact."""

from bench import p, r, stock, inputs, read, digest, exact, encode, join, exclusive, save

if __name__ == "__main__":
    d, files = inputs("washer")
    receipt = read(p / "washer.json")
    assert files == receipt["inputs"] and digest(stock) == receipt["stock"]
    assert receipt["groups"][-1]["route"] == "stock"
    assert digest(p / "washer.mp4") == receipt["sha256"]
    path = r / "tail-retry"
    path.mkdir()
    output = p / "washer-retry.mp4"
    assert not output.exists()
    log = dict(input=receipt["sha256"], stock=receipt["stock"], jobs=[], locks=[], retained=[])
    with exclusive("diagnostic-washer-last-20") as (fd, meter):
        dest = path / "220"
        dest.mkdir()
        frames = exact(fd, d, dest, 220, 20, log["jobs"])
        log["encoded"] = encode(dest, 220, frames)
        for group in receipt["groups"][:-1]:
            name = f"{group['first']:03}"
            target = r / "out-washer" / name
            h = digest(target / "group.mp4")
            assert h == group["encoded"]["sha"]
            log["retained"].append(h)
            (path / name).symlink_to(target, target_is_directory=True)
        log["sha256"], log["repeats"] = join(path, output)
    log["locks"].append(meter)
    log["total"] = meter["wall"] + receipt["wall"]
    log["speed"] = read(p / "washer-64.json")["wall"] / log["total"]
    save(p / "washer-retry.json", log)
    print(log["total"], log["speed"])
