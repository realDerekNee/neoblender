"""Read a relight_batch archive independently with the OpenEXR Python library."""

import json
import sys

import numpy as np
import OpenEXR


def check(path):
    with OpenEXR.File(path, separate_channels=True) as f:
        groups = json.loads(f.header()["neoblenderLightGroups"])
        assert {"world", "emissive"}.issubset(groups.values())
        assert len(set(groups.values())) == len(groups)
        planes = {name: c.pixels for name, c in f.channels().items()}
        expected = {
            prefix + key for prefix in ["", "Raw.", "Albedo.", *(g + "." for g in groups)] for key in "RGB"
        }
        expected |= {"Normal.X", "Normal.Y", "Normal.Z", "Depth.Z"}
        assert set(planes) == expected
        h, w = planes["R"].shape
        for key, v in planes.items():
            assert v.shape == (h, w) and v.dtype == np.float32 and np.isfinite(v).all(), key
        error = 0.0
        for k in "RGB":
            raw = planes["Raw." + k]
            summed = sum(planes[g + "." + k].astype(np.float64) for g in groups)
            error = max(error, float(np.max(np.abs(summed - raw) / (1 + np.abs(raw)))))
        assert error < 1e-4, error
        return {
            "width": w,
            "height": h,
            "channels": len(planes),
            "groups": groups,
            "max_scaled_error": error,
            "raw_peak": max(float(planes["Raw." + k].max()) for k in "RGB"),
            "min_normal": min(float(planes["Normal." + k].min()) for k in "XYZ"),
        }


if __name__ == "__main__":
    print(json.dumps(check(sys.argv[1]), ensure_ascii=False))
