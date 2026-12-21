"""Reproduce the two main R4 tables directly from the accepted same-ticket rows."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
with (root / 'frames.csv').open() as f:
    frames = list(csv.DictReader(f))
with (root / 'pairs.csv').open() as f:
    pairs = list(csv.DictReader(f))
scenes = dict(h='手机', s='音箱', c='Classroom', p='香水诊断')
quality = []
times = []
for select in sys.argv[2:]:
    batch, code, arm = select.split('/')
    rows = [r for r in frames if (r['batch'],r['code']) == (batch,code)]
    control, = (r for r in rows if r['arm'] == 'Cycles')
    candidate = [r for r in rows if r['arm'] == arm]
    initial = [r for r in rows if r['arm'] == 'A']
    contrast, = (r for r in pairs if r['ticket'] == control['ticket'] and r['arms'] == 'A'+arm)
    assert len(candidate) == len(initial) == int(contrast['count'])
    for r in candidate + initial:
        assert r['ticket'] == control['ticket'] and r['reference_sha'] == control['reference_sha']
        assert json.loads(r['flags'])['NB_STILL_EXACT_GUIDES'] == 0 and int(r['guide_hits']) == 0
    field = lambda key: median(float(r[key]) for r in candidate)
    worst = lambda key: max(abs(float(r[key])) for r in candidate)
    pair = lambda key: f"{field(key):.2f} / {float(control[key]):.2f}"
    ratio = float(control['wall_ms']) / field('wall_ms')
    label = f"{scenes[code]} · {batch} {arm}"
    times.append([label, f"{float(contrast['warm_ms_A']):.2f}", pair('wall_ms'), f"{ratio:.3f}×",
                  f"{float(contrast['warm_ms_median_pct']):+.2f}%", pair('last_wall_ms'), pair('first_ms')])
    quality.append([label, f"{worst('noise_pct'):.5f} / {float(control['noise_pct']):.5f}",
                    f"{worst('bias_pct'):.4f} / {abs(float(control['bias_pct'])):.4f}",
                    f"{worst('worst_pct'):.4f} / {float(control['worst_pct']):.4f}",
                    f"{sum(r['passes']=='True' for r in candidate)}/{len(candidate)}"])


def table(header, values):
    print('| ' + ' | '.join(header) + ' |')
    print('|---|' + '---:|'*(len(header)-1))
    for row in values:
        print('| ' + ' | '.join(row) + ' |')
    print()


table(['场景与版本', '本票 A 热帧', '热帧 Neo / Cycles', '热帧倍数', '配对变化', '落图帧 Neo / Cycles', '首帧 Neo / Cycles'], times)
table(['场景与版本', '噪声', '整图绝对偏差', '最差通道', '整图通过次数'], quality)
