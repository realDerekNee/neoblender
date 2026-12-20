"""Measure positional error without moving a single pixel in the comparison."""

from locations9 import *
from scipy.optimize import minimize
from scipy.ndimage import map_coordinates


def align_residuals(out, tag, cy):
    audit = []
    for i in sites:
        folder = root / "hero" / key("perfume", i)
        x, y, w, h = glass["perfume", i]
        sx, sy, sw, sh = x - 12, y - 12, w + 24, h + 24

        def highpass(p):
            z = patch(p, sx, sy, sw, sh) @ W
            return z - gaussian_filter(z, 1.1)

        a, b, truth = [
            highpass(folder / p) for p in ("reference-1024.png", "holdout.png", "reference-2048.png")
        ]
        for candidate, p in [
            ("A vs B", None),
            ("R8", base8 / "pilot" / "take" / "perfume" / f"{i-1:03d}.png"),
            (tag, base / tag / "study" / "perfume" / f"{i-1:03d}.png"),
            (cy, base / cy / str(i) / "mix.png"),
        ]:
            if p and not p.exists():
                continue
            ref = a if p is None else truth
            test = b if p is None else highpass(p)
            yy, xx = np.mgrid[12 : h + 12, 12 : w + 12]
            target = ref[yy, xx].ravel()

            def objective(offset):
                v = map_coordinates(test, [yy + offset[1], xx + offset[0]], order=3).ravel()
                return 1.0 - np.corrcoef(target, v)[0, 1]

            coarse = min(((objective([dx, dy]), dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)))
            result = minimize(objective, coarse[1:], method="L-BFGS-B", bounds=[(-2, 2)] * 2)
            row = dict(
                frame=i,
                variant=candidate,
                dx=result.x[0],
                dy=result.x[1],
                fixed=1 - objective([0, 0]),
                fit=1 - result.fun,
            )
            print(i, candidate, *[round(v, 4) for v in list(row.values())[2:]])
            audit.append(row)
    table(out / "alignment.csv", audit)


if __name__ == "__main__":
    align_residuals(Path(sys.argv[1]), *sys.argv[2:])
