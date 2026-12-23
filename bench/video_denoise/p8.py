"""Score the 17-frame physics-audit slider. Accept decoded RGBA files only."""
import csv
import sys
from pathlib import Path

import numpy as np

from parity import metrics, failed


def analyze(directory, controls, out):
    def read(path):
        return np.fromfile(path, np.uint8).reshape(17, 128, 192, 4)[..., :3].astype(np.float64)

    video = read(directory/'candidate.rgba')
    still = read(controls/'still.rgba')
    reference = read(controls/'reference.rgba')
    previous = None
    rows = []
    for i in range(len(reference)):
        row, previous = metrics(i, video[i], still[i], reference[i], (48, 32, 144, 96), previous)
        rows.append(row)
    with (out/'p8-parity.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for k in ['video', 'still']:
        psnr, crop, time, motion = [np.array([r[k + suffix] for r in rows if r[k + suffix] is not None])
                                    for suffix in ['_db', '_crop_db', '_temporal_rmse', '_moving_mae']]
        print(k, 'PSNR', psnr.mean(), 'worst', psnr.min(), 'F', psnr.argmin(), 'crop', crop.mean(),
              'tRMSE', np.sqrt(np.mean(time**2)), 'moving MAE', motion.mean())
    print('full, crop, temporal, moving, all',
          sum(r['delta_db'] >= 0 for r in rows), sum(r['crop_delta_db'] >= 0 for r in rows),
          sum(r['video_temporal_rmse'] <= r['still_temporal_rmse'] for r in rows[1:]),
          sum(r['video_moving_mae'] <= r['still_moving_mae'] for r in rows[1:]),
          sum(not failed(r) for r in rows))


if __name__ == '__main__':
    analyze(*map(Path, sys.argv[1:]))
