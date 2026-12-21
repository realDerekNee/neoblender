"""Use one timed film per independent seed. Never average outputs for scoring."""
from pathlib import Path
import os, csv, json, hashlib
import numpy as np
from review_aov import read_aov, read_film, blocks
D = Path(os.environ.get("R2_DATA", Path(__file__).parent))
R = Path(os.environ["R2_OUT"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    ref_path = D / 'perfume_glass-small.npy'
    ref = np.load(ref_path, allow_pickle=False).astype(float)
    assert ref.shape == (360, 640, 3)
    rows = list(csv.DictReader((R / "frames.csv").open()))
    stages = {k: [] for k in ("raw", "oidn", "rgb", "full")}
    for batch, target, seeds in [("glass", "D", (73, 389, 607)), ("hold", "B", (1709, 8867, 3209))]:
        for seed in seeds:
            probe = D / "sampled/p" / str(seed)
            stats = json.loads((probe / "stats.json").read_text())
            assert stats['diagnostic'] and stats['ref'] == digest(ref_path)
            stages['raw'].append(read_aov(probe)[0])
            stages['oidn'].append(np.fromfile(probe / "filtered.bin", dtype="<f4").reshape(ref.shape).astype(float))
            for stage, arm in (("rgb", "A"), ("full", target)):
                pair = sorted([r for r in rows if r['batch'] == batch and r['arm'] == arm
                               and int(r['seed']) == seed], key=lambda r: r['run'])
                assert len(pair) == 2
                film = pair[0]
                at = D / batch / 'p' / film['run']
                assert film['reference_sha'] == digest(ref_path)
                assert film['linear_sha'] == digest(next(at.glob("*.f32")))
                assert json.loads(film['flags'])['NB_STILL_EXACT_GUIDES'] == 0
                assert int(film['cap']) == 1536
                stages[stage].append(read_film(at))
            assert np.array_equal(stages['rgb'][-1], read_film(probe))
    return ref, stages


def components(stack, ref):
    views = dict(inside_blocks=lambda x: blocks(x[196:231, 309:339]),
                 inside=lambda x: x[196:231, 309:339],
                 corner=lambda x: x[262:285, 355:372],
                 band=lambda x: x[285:, 355:372], rim=lambda x: x[285:, 355],
                 right=lambda x: x[152:238, 355:388], reflection=lambda x: x[262:, 247:392])
    for roi, crop in views.items():
        data = np.stack([crop(x) for x in stack])
        avg = data.mean(axis=0)
        gt = crop(ref)
        assert np.isfinite(data).all() and np.isfinite(gt).all()
        n = len(data)
        mse = np.square(data - gt).mean()
        var = np.var(data, axis=0, ddof=1).mean()
        mean_mse = np.square(avg - gt).mean()
        assert n == 6 and abs(mean_mse - var/n - (mse-var)) < 1.e-10
        yield dict(region=roi, n=n, rms=mse**.5, across_seed_sd=var**.5,
                   remaining_rms=max(0., mse-var)**.5, random_share_pct=100*var/mse,
                   six_mean_rms=mean_mse**.5, six_mean_sd_ratio=avg.std()/gt.std(),
                   six_mean_corr=np.corrcoef(avg.ravel(), gt.ravel())[0, 1])


if __name__ == "__main__":
    ref, stages = collect()
    rows = [dict(stage=stage, **row) for stage, films in stages.items() for row in components(films, ref)]
    with (R / 'glass-components.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        if row['region'] in ('inside_blocks', 'band', 'rim', 'corner'):
            print(row['region'], row['stage'], *(round(row[x], 6) for x in [
                'rms', 'across_seed_sd', 'remaining_rms', 'random_share_pct', 'six_mean_sd_ratio', 'six_mean_corr']))
