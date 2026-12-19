"""Isolate sensor, endpoint and NN effects, holding camera samples and path seeds fixed."""

import sys
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from gate8 import p, r, native, attempt, assess6, save, table

scene = "classroom"
coords = np.s_[5::8, 3::8]
yy, xx = np.indices((1080, 1920))


def sample(a):
    return a[coords].reshape((-1,) + a.shape[2:])


def export(i):
    rec, _ = attempt("mixed", scene, i)
    file = r / "mixed" / rec["name"]
    rays = np.fromfile(file.with_suffix(".rays"), "<u4").reshape(-1, 304, 2)

    def layers(n):
        return np.fromfile(file.with_suffix(".layers" + str(n)), "<f2").reshape(-1, 4, 3, 12)[:, :, :, :4]

    def image(ext):
        return sample(np.fromfile(file.with_suffix("." + ext), "u1").reshape(1080, 1920, 4)[:, :, :3])

    local, history = layers(1), layers(0)
    assert np.array_equal(local[:, :, :, 3], history[:, :, :, 3])
    assert np.max(abs(local[:, :, :, 3].astype("f").sum(2) - 1)) < 0.001
    mixed = (local[:, :, 1, 3] > 0).any(1)
    images = np.stack([image(k) for k in ("unfiltered1", "unfiltered0", "local", "rgba")])
    np.savez_compressed(
        p / f"observations-{i:03}.npz",
        index=np.flatnonzero(mixed),
        local=local[mixed],
        history=history[mixed],
        rays=rays[mixed],
        images=images[:, mixed],
    )


def endpoints(i, idx, local, history, rays):
    q = local[:, :, :, 3].astype("f8") * 0.25
    tags = rays[:, 256:, 0].reshape(-1, 4, 3, 4)
    values = rays[:, 256:, 1].view("<f4").reshape(-1, 4, 3, 4).astype("f8")
    valid = values > 0
    assert np.array_equal(valid.any(-1), q > 0)
    actual = (values - 1) * valid
    weights = q / np.maximum(1, valid.sum(-1))
    contribution = actual.sum(-1) * weights

    def luma(image):
        return image[:, :, :, :3] @ np.array([0.2126, 0.7152, 0.0722]) * 0.25

    direct, integrated = luma(local), luma(history)
    assert np.abs(direct - contribution).mean() < 0.0001
    oracle = rays[:, :256, 1].view("<f4")
    true = oracle.mean(1, dtype="f8")
    err = np.abs(np.stack([contribution, direct, integrated]).sum((2, 3)) - true)
    subset = []
    logs = []
    for k, site in enumerate(idx):
        group = rays[k, :256, 0]
        # Sum the observed mass and radiance of each final guide ID independently.
        ids, inverse = np.unique(np.concatenate([group, tags[k][valid[k]]]), return_inverse=True)
        n = len(ids)
        a, b = inverse[:256], inverse[256:]
        mass = np.bincount(a, minlength=n) / 256.0
        light = np.bincount(a, weights=oracle[k], minlength=n) / 256.0
        target = light / np.where(mass > 0, mass, 1)
        weights_k = np.broadcast_to(weights[k, :, :, None], (4, 3, 4))[valid[k]]
        freq = np.bincount(b, weights=weights_k, minlength=n)
        signal = np.bincount(b, weights=actual[k][valid[k]] * weights_k, minlength=n)
        # Counterfactual with estimated coverage and oracle conditional means.
        # Endpoints missing from the oracle keep their observed contribution.
        ideal = np.where(mass > 0, target * freq, signal)
        # History is identifiable per endpoint only for pure packets.
        pure = (~valid[k] | (tags[k] == tags[k, :, :, :1])).all(-1)
        good = (q[k] > 0) & pure
        pure_ids = np.searchsorted(ids, tags[k, :, :, 0][good])
        observed = np.bincount(pure_ids, weights=integrated[k][good], minlength=n)
        contaminated = (
            np.bincount(b, weights=np.broadcast_to((~pure)[:, :, None], (4, 3, 4))[valid[k]], minlength=n)
            > 0
        )
        distinct = int((mass > 0).sum())
        row = [
            distinct,
            mass[freq == 0].sum(),
            light[freq == 0].sum(),
            freq[mass == 0].sum(),
            q[k][~pure].sum(),
            abs(ideal - light).sum(),
            abs(signal - ideal).sum(),
            abs(ideal.sum() - true[k]),
            abs(signal.sum() - true[k]),
            abs(direct[k].sum() - true[k]),
            abs(integrated[k].sum() - true[k]),
            abs(observed[~contaminated] - ideal[~contaminated]).sum(),
        ]
        subset.append(row)
        for j, key in enumerate(ids):
            logs.append(
                dict(
                    frame=i,
                    x=int(site % 240) * 8 + 3,
                    y=int(site // 240) * 8 + 5,
                    id=int(key),
                    target_area=mass[j],
                    target_Y=target[j],
                    area=freq[j],
                    Y=signal[j] / freq[j] if freq[j] else "",
                    history_Y=observed[j] / freq[j] if freq[j] and not contaminated[j] else "",
                )
            )
    assert np.isfinite(err).all()
    return np.asarray(subset), logs


def analyze(i):
    with np.load(p / f"observations-{i:03}.npz") as data:
        idx = data["index"]
        values, logs = endpoints(i, idx, data["local"], data["history"], data["rays"])
        images = data["images"]
    w = assess6.luma(assess6.read("truth", scene, i)[0].astype("f"))
    base = sample(assess6.luma(native("base64", scene, i).astype("f")))[idx]
    y = sample(w)[idx]
    errors = np.abs(np.vstack((base, assess6.luma(images.astype("f")))) - y)
    front = sample(yy)[idx] >= 640
    window = (sample(xx)[idx] >= 1488) & ~front
    edge = sample(maximum_filter(w, 3) - minimum_filter(w, 3))[idx] >= 24
    failed = errors[-1] > errors[0]
    groups = [
        ("all", np.ones_like(edge)),
        ("window", window),
        ("front", front),
        ("front_edge", front & edge),
        ("front_loss", front & failed),
        ("edge_loss", front & edge & failed),
        ("edge_single", front & edge & (values[:, 0] == 1)),
        ("edge_many", front & edge & (values[:, 0] >= 3)),
    ]
    rows = []
    for group, sel in groups:
        if not sel.any():
            continue
        rows.append(
            dict(
                frame=i,
                group=group,
                n=int(sel.sum()),
                **dict(zip(("base", "raw", "time", "nn", "both"), errors[:, sel].mean(1, dtype="f8"))),
                **dict(
                    zip(
                        (
                            "endpoint_count",
                            "missing_mass",
                            "missing_Y",
                            "unknown_mass",
                            "mixed_ids",
                            "area_L1",
                            "brightness_L1",
                            "ideal_error",
                            "local_error",
                            "packed_error",
                            "integrated_error",
                            "pure_history_L1",
                        ),
                        values[sel].mean(0),
                    )
                ),
            )
        )
    return rows, logs


if __name__ == "__main__":
    rows, logs = [], []
    for i in (16, 103, 229):
        if "--pack" in sys.argv:
            export(i)
        a, b = analyze(i)
        rows.extend(a)
        logs.extend(b)
    for group in dict.fromkeys(v["group"] for v in rows):
        selected = [v for v in rows if v["group"] == group]
        n = sum(v["n"] for v in selected)
        row = dict(frame="all", group=group, n=n)
        for k in list(selected[0])[3:]:
            row[k] = sum(v[k] * v["n"] for v in selected) / n
        rows.append(row)
        print(group, n, *(round(float(v), 5) for v in list(row.values())[3:]))
    for name, result in (("ablation", rows), ("endpoints", logs)):
        file = p / (name + ".csv")
        if "--verify" in sys.argv:
            for a, b in zip(table(file), result, strict=True):
                for k, v in b.items():
                    assert a[k] == str(v) or abs(float(a[k]) - v) < 1e-6
        else:
            save(file, result)
