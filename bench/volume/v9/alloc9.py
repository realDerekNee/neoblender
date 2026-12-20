"""Audit cost and spatial coverage of a recorded pilot; no reference data goes into selection."""

from gate9 import *
import gzip
from scipy.ndimage import maximum_filter, convolve
from evidence import table


def footprint(radius):
    # The dilation includes the centre of a candidate, so ignore nearby sites.
    z = np.zeros((radius * 2 + 1, radius * 2 + 1), np.uint8)
    z[::3, ::3] = 1
    z[radius, radius] = 0
    return z


def count_blocks(mask, r):
    # Kernel is sparse and the only offsets are multiples of three.
    a = np.pad(mask, r)
    h, w = mask.shape
    z = np.zeros_like(mask, dtype=np.uint8)
    for y, x in zip(*np.nonzero(footprint(r))):
        z += a[y : y + h, x : x + w]
    return z


def stored(path, dtype, shape, offset=0):
    if path.is_file():
        return np.memmap(path, dtype, "r", offset=offset, shape=shape)
    with gzip.open(str(path) + ".gz", "rb") as f:
        f.seek(offset)
        return np.frombuffer(f.read(int(np.prod(shape)) * np.dtype(dtype).itemsize), dtype).reshape(shape)


def estimate(tag, n):
    out = []
    d = base / tag / f"moments-{n}"
    for i in sites:
        f = d / str(i)
        raw = stored(f.with_suffix(".aov"), "<f4", (1080, 1920, 3), offset=8)
        mom = stored(f.with_suffix(".moment"), "<f4", (1080, 1920))
        assert (stored(f.with_suffix(".samples"), "<u2", (1080, 1920)) == n).all()
        total = (raw @ W * n) ** 2
        mx = raw.max(-1) * n
        stable = count_blocks(total > 0.28 * n * mom, 6)
        noisy = count_blocks((mom > 0) & (total < 0.07 * n * mom), 6)
        middle = maximum_filter((stable >= 3) & (noisy >= 8), 3, mode="constant")
        x, y, w, h = glass["perfume", i]
        ref = peaks(root / "hero" / key("perfume", i) / "reference-2048.png", (x, y, w, h))
        for threshold in [1.2 * n, 128, 180, 256, 384, 512, 800, "dual"]:
            dual = threshold == "dual"
            spikes = (mx > (max(256, 1.2 * n) if dual else threshold)) & (total < 5 * mom)
            for r in ((6,) if dual else (3, 6)):
                counts = count_blocks(spikes, r)
                if dual:
                    # The wide test is stricter, so overlapping inner votes don't change a union.
                    counts |= count_blocks((mx > max(768, 4 * n)) & (total < 5 * mom), 18)
                for need in ((1,) if dual else (1, 2)):
                    # Count the active centres, never dilate a vote onto its own source.
                    full = maximum_filter(counts >= need, 3, mode="constant")
                    region = full[y : y + h, x : x + w]
                    row = dict(
                        frame=i,
                        threshold=threshold,
                        radius=r,
                        needed=need,
                        spikes=int(spikes.sum()),
                        full=int(full.sum()),
                        middle=int((middle & ~full).sum()),
                        budget=n + ((320 - n) * (middle & ~full).sum() + (1792 - n) * full.sum()) / full.size,
                        covered=int(region[tuple(ref.T)].sum()),
                        ref=len(ref),
                        line=int(region.sum()),
                        body=int(full[690:814, 720:964].sum()),
                    )
                    out.append(row)
    return out


def summarize(rows):
    for t in dict.fromkeys(r["threshold"] for r in rows):
        for r, k in [(6, 1), (3, 1), (6, 2)]:
            q = [x for x in rows if (x["threshold"], x["radius"], x["needed"]) == (t, r, k)]
            if not q:
                continue
            print(
                t,
                r,
                k,
                "high, spp, hits, body",
                round(np.mean([x["full"] for x in q])),
                round(np.mean([x["budget"] for x in q]), 1),
                sum(x["covered"] for x in q),
                sum(x["body"] for x in q),
            )


if __name__ == "__main__":
    result = estimate(sys.argv[1], int(sys.argv[2]))
    summarize(result)
    table(Path(sys.argv[3]), result)
