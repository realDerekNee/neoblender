"""Prepare homogeneous projections for sample-by-sample Vector accumulation."""
import numpy as np


def prepare(folder, spec):
    rows = spec["layer_blocks"]
    if not any("projection" in row for row in rows):
        return
    count = sum(block[1] if "deform" in row else 1
                for block, row in zip(spec["blocks"], rows, strict=True) if "projection" in row)
    if count * 9 + 4 * len(rows) + 1 > 1 << 24:
        raise ValueError("motion table too large for exact film offsets")
    with (folder/"motion.bin").open("wb") as stream:
        first = 0
        for block, row in zip(spec["blocks"], rows, strict=True):
            n = block[1]
            start, first = first, first+n
            if "projection" not in row:
                continue
            matrix = np.asarray(row["projection"], np.float64)
            if matrix.shape != (3, 4, 4) or not np.isfinite(matrix).all():
                raise ValueError("expected three finite camera transforms")
            clip = matrix[:, [0, 1, 3]]
            if "deform" not in row:
                clip.astype("<f4").tofile(stream)
                continue
            path = folder/f"deform{int(row['deform'])}.npy"
            track = np.load(path, mmap_mode="r", allow_pickle=False)
            if row["first_triangle"] != start or track.shape != (n, 3, 3, 3):
                raise ValueError("unaligned deformation track")
            # Interpolate homogeneous (X, Y, W) at the hit, then divide by
            # W on device. Interpolating screen velocities is not equivalent.
            for k in range(0, n, 16384):
                batch = track[k:k+16384]
                data = np.zeros((len(batch), 3, 3, 4), dtype="<f4")
                data[..., :3] = np.einsum("tij,ntkj->ntik", clip[..., :3], batch) + clip[..., 3:]
                data.tofile(stream)
        if stream.tell() != count*144:
            raise ValueError("wrong projection table length")
