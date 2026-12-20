"""Check a Cycles movie that replaced interrupted timing chunks with isolated frames."""
import argparse
import csv
import json
import math
from pathlib import Path

from cycles_movie import PROFILES, has_overlap, load_records
from movie_times import check_chunks


def audit(name, original, final):
    """Accept only fresh measurements of complete, previously contaminated chunks."""
    if not original or len(original) != len(final):
        raise ValueError('unaligned or empty frame sets')
    check_chunks(name, original)
    check_chunks(name, final, require_isolation=True)
    last = max(row['ended'] for row in original)
    if not math.isfinite(last):
        raise ValueError('invalid acquisition time')
    rejected = {row['part'] for row in original if has_overlap([row])}
    rows = []
    for index, (before, after) in enumerate(zip(original, final)):
        for row in (before, after):
            if row['frame'] != index or not math.isfinite(row['started']) or not math.isfinite(row['ended']):
                raise ValueError('invalid frame order or clock')
            if abs(row['ended'] - row['started'] - row['seconds']) > 0.01:
                raise ValueError('render time and frame clock disagree')
        replay = before['part'] in rejected
        if not replay and before != after:
            raise ValueError('isolated measurement replaced')
        if replay:
            fields = ('spp', 'seed', 'device', 'blender', 'threshold', 'min_samples', 'studio_grade', 'oidn')
            if any(before.get(key) != after.get(key) for key in fields):
                raise ValueError('settings changed during replay')
            if after['started'] < last or after['part'] != f'{name}-{index:03}-{index:03}.mp4':
                raise ValueError('missing fresh render')
            last = after['ended']
        rows.append(dict(frame=index, replay=replay, original_part=before['part'], final_part=after['part'],
                         original_overlap=json.dumps(before['render_overlap'] + before['encode_overlap']),
                         isolated_s=after['seconds'], encode_s=after['encode_seconds']))
    return rows


def verify(root, name):
    config = json.loads((root/'capture.jsonl').read_text().splitlines()[0])
    def read(path):
        return load_records(path, name, config['spp'], config.get('threshold'), grade=config.get('studio_grade'))
    first = read(root/'first-pass'/'capture.jsonl')
    final = read(root/f'{name}.jsonl')
    if len(final) != PROFILES[name][1] or final != read(root/'capture.jsonl'):
        raise ValueError('incomplete timing')
    rows = audit(name, first, final)
    for row, result in zip(rows, final):
        if not (root/row['final_part']).is_file():
            raise ValueError('missing chunk')
        if row['replay']:
            cache = root/'retry'/f"{row['frame']:03}"
            if result != json.loads((cache/'measured.json').read_text()):
                raise ValueError('inconsistent retry log')
            if not (root/row['final_part']).samefile(cache/row['final_part']):
                raise ValueError('different replay output')
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('scene', choices=PROFILES)
    cli.add_argument('directory', type=Path)
    cli.add_argument('csv', type=Path)
    args = cli.parse_args()
    records = verify(args.directory, args.scene)
    with args.csv.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print('frames', len(records), 'replayed', sum(r['replay'] for r in records),
          'total seconds', sum(r['isolated_s'] + r['encode_s'] for r in records))
