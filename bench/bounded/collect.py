"""Collect completed process receipts. This tool never launches the renderer."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from audit import audit

HERE = Path(__file__).resolve().parent
INSTANCE_FIELDS = (
    'adaptive', 'wave_target_ms', 'denoiser', 'film_ao', 'noisy_guides', 'denoise_guides',
    'depth_alpha_threshold', 'spp', 'sample_group', 'device', 'material_queries',
    'scattering', 'denoise_ao', 'effective_controls', 'query', 'ribbon', 'camera_passes',
    'wave_capacity_paths', 'stages', 'wave_bands', 'denoise_ms', 'trace_ms',
)


def receipt(folder):
    record, _, groups = audit(folder)
    record.pop('peak', None)
    record['verified_groups'] = groups
    if record['arm'] not in ('new', 'protected', 'old'):
        raise ValueError('unrecognized arm')
    if not all(re.fullmatch('[0-9a-f]{64}', record[k]) for k in ('input_sha256', 'exe')):
        raise ValueError('input and binary hashes required')
    record['env'].pop('NB_GPU_LOG', None)
    if record['entry'] == 'instanced':
        payload = next(line[7:] for line in (folder/'stdout').read_text().splitlines()
                       if line.startswith('RESULT '))
        result = json.loads(payload)
        if (record['size'] != [result['width'], result['height']] or record['seed'] != result['seed']
                or len(record['ms']) != len(result['ms'])):
            raise ValueError('instanced receipt does not describe these frames')
        for name in INSTANCE_FIELDS:
            if name in result:
                record[name] = result[name]
        record['trace_film_ms'] = result['ms']
        record.pop('trace', None)
    elif record['entry'] == 'gpu_bench':
        active = re.findall(r'nb: active (\d+)/\d+ after (\d+)', (folder/'stderr').read_text())
        record['active'] = [list(map(int, pair)) for pair in active]
        if active and int(active[-1][0]) == 0:
            record['spp'] = int(active[-1][1])
    elif record['entry'] != 'production':
        raise ValueError('unknown renderer entry')
    return record


def collect(root, folders):
    # The destination is separate from the immutable per-process records.
    root.mkdir(parents=True, exist_ok=False)
    data = [receipt(folder) for folder in folders]
    (root/'runs.json').write_text(json.dumps(data, indent=1)+'\n')

    def run(tool, *args):
        subprocess.run([sys.executable, '-B', HERE/tool, *args], check=True)

    run('audit.py', '--csv', root/'commands.csv.gz', *folders)
    run('tables.py', '--write', root)
    run('pairs.py', '--write', root)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    p.add_argument('folders', nargs='+', type=Path)
    args = p.parse_args()
    collect(args.destination, args.folders)
