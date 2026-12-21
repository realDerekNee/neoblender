"""Verify published bounded-command records without invoking Metal."""
import ast
import csv
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent


def records(name):
    with (root / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def main():
    width, pixels = 131, 131 * 83
    commands = defaultdict(list)
    for row in records('emitter-commands'):
        commands[row['batch'], row['case'], int(row['frame'])].append(row)
    for batch, frames in [('smoke',1), ('twice',2), ('finalgrid',2)]:
        rows = records('emitter-' + batch)
        assert len(rows) == 8
        matched = defaultdict(set)
        for result in rows:
            name = result['name']
            minimum, paced, compact = map(int, (name[1:3], name.split('-')[1][-1], name[-1]))
            active = dict(ast.literal_eval(result['active']))
            assert list(active) == list(range(minimum + 16, 80, 16))
            matched[minimum,paced].add((result['linear_sha'], result.get('raw_sha'), result['active']))
            counts = []
            peak = 0
            for frame in range(1,frames+1):
                trace = commands.pop((batch,name,frame))
                counts.append(len(trace))
                sample = base = 0
                live = pixels
                for index, event in enumerate(trace,1):
                    data = {k:int(v) for k,v in event.items() if k not in ('batch','case','gpu_ms')}
                    assert data['tile'] == index and data['start'] == sample and data['first_row'] == base
                    assert data['paced'] == paced and data['compact'] == compact
                    assert data['first'] == minimum+16 and 0 <= float(event['gpu_ms']) <= 20
                    if base == 0:
                        end = data['stop']
                        assert sample < end <= min([x for x in active if x>sample] + [80])
                    assert data['stop'] == end and live == data['live']
                    lanes = live if compact and live <= pixels*3//4 else pixels
                    assert lanes == data['lanes'] and data['rows'] > 0
                    n = min(data['rows']*width, lanes-base*width) * (end-sample)
                    assert 0 < n <= 65536 and n == data['paths'] and data['groups'] == (n+63)//64
                    assert all(0 <= data[k] <= n for k in ('next_count','shadow','current'))
                    peak = max(peak,n)
                    base += data['rows']
                    assert base <= (lanes+width-1)//width
                    if base * width >= lanes:
                        sample,base = end,0
                        live = active.get(end, live)
                assert sample == 80 and base == 0
            assert sum(counts) == int(result['commands']) and peak == int(result['max_paths'])
            if frames > 1:
                assert counts == ast.literal_eval(result['per_frame'])
        assert len(matched)==4 and all(len(v)==1 for v in matched.values())
        print(batch, sum(int(row['commands']) for row in rows), 'commands verified')
    assert not commands


if __name__ == '__main__':
    main()
