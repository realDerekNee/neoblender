"""Export the ten README records without imputing missing timings or selecting a different build."""
import csv, json, math
from pathlib import Path
D=Path(__file__).resolve().parent
def main():
    data=json.loads((D/'results.json').read_text())
    meta=data['final_build']
    with (D/'summary.csv').open() as f:
        by_line=dict(enumerate(csv.DictReader(f),2))
    details={'perfume':'九组整图数值通过，200% 暗部、右缘和倒影不合格'}
    holdout={r['scene']:r for r in json.loads((D/'holdout-audit.json').read_text())['scenes']}
    assert set(holdout)=={item['id'] for item in data['suite']['scenes'] if item['untuned']}
    delivered=[]
    items=data['suite']['scenes']
    assert len(items)==len({x['id'] for x in items})==10
    assert sum(x['untuned'] for x in items)==4
    for r in items:
        assert r['build']==meta['commit']==data['suite']['build']
        file,number=r['source'].rsplit(':',1)
        row=by_line[int(number)]
        assert file=='reports/renderer-integrated/r14/final2/final/summary.csv' and row['id']==r['id']
        assert row['source']==r['source'] and row['head']==r['build'] and row['result']==r['result']
        assert (row['untuned']=='True')==r['untuned']
        if r['x'] is None:
            assert r['cycles_s'] is r['neo_s'] is None and row['certified']=='False'
        else:
            assert row['certified']=='True' and math.isclose(r['x'],r['cycles_s']/r['neo_s'],rel_tol=1e-12)
        extra=holdout.get(r['id'],{})
        if extra:
            assert extra['certified']==(r['x'] is not None) and extra['build']==r['build']
            assert extra['x']==r['x']
        delivered.append(dict(**r,reason=extra.get('reason',details.get(r['id'],r['result'])),
                              diagnostic_source=extra.get('evidence','review/REPORT.md' if r['id']=='perfume' else None),
                              machine=meta['machine'],blender=meta['blender'],threshold=meta['threshold']))
    with (D/'readme-scenes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(delivered[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(delivered)
    print(data['status'],sum(x['x'] is not None for x in delivered),'of 10 rows available')
if __name__=='__main__':main()
