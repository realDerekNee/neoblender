#!/usr/bin/env python3
"""Summarize paired trials without throwing away any samples or averaging speedups."""
import argparse,json,math,statistics
from pathlib import Path
from measure import write
from load_check import admitted

def stats(before,after):
    m=statistics.median
    def pct(x,y):
        return 100*(x-y)/x
    deltas=[a-b for a,b in zip(before,after)]
    pct_changes=[pct(a,b) for a,b in zip(before,after)]
    assert len(deltas)==len(before)==len(after)
    return {
        'baseline_ms':round(m(before),3),'candidate_ms':round(m(after),3),
        'pct_from_medians':round(pct(m(before),m(after)),3),
        'paired_ms_saved':round(m(deltas),3),
        'paired_pct_saved':round(m(pct_changes),3),
        'paired_pct_mad':round(m([abs(d-m(pct_changes)) for d in pct_changes]),3),
        'range_pct_saved':[round(min(pct_changes),3),round(max(pct_changes),3)],
        'faster_pairs':sum(x>0 for x in deltas),'pairs':len(deltas)
    }

def samples(row):
    checks=[q for pair in row.get('load',[]) for v in pair.values() for q in v]
    if not checks:return {}
    optional={}
    if 'blender' in checks[0]:
        assert all('blender' in q for q in checks)
        optional=dict(background_range=[min(v['blender'] for v in checks),max(v['blender'] for v in checks)])
    else:assert not any('blender' in q for q in checks)
    return dict(samples=len(checks),**optional,
        max_render=max(v['render'] for v in checks),max_build=max(v['other'] for v in checks),
        end_with_new_activity=sum(not admitted(q) for q in checks))

def render(raw):
    before,after=raw['binaries']
    cases={}
    for k,row in raw['cases'].items():
        assert len(row['runs'])==raw['repeats']
        if raw['suite']=='walk':assert len(row['png_sha256'])==1
        item=cases[k]={'load':samples(row),'sha256':row['png_sha256']}
        for field in ['trace_ms','wall_ms','denoise_ms','user_ms','ms']:
            vals=[[test[build][field] for test in row['runs']] for build in (before,after)]
            if min(vals[0])>0:item[field]=stats(*vals)
    return cases

def cold(raw):
    out={}
    for scene,row in raw['cases'].items():
        item=out[scene]=dict(load=samples(row),hits=row['layout_hits'],first_ms=row['first_ms'],warm_ms=row['ms'])
        assert len(row['pairs'])==raw['pairs']
        assert len(row['output_sha256'])==raw['edits']+1
        for base in ('before','legacy'):
            if base not in raw['binary_sha256']:continue
            item[base]=dict(first=stats(*[[p[b]['first_ms'] for p in row['pairs']] for b in (base,'after')]),
                           warm=stats(*[[v for p in row['pairs'] for v in p[b]['warm_ms']] for b in (base,'after')]))
        assert item['hits']['after']==raw['edits']*raw['pairs']
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('files',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    out={}
    for file in a.files:
        d=json.loads(file.read_text())
        data=out[file.stem]=cold(d) if 'edits' in d else render(d)
        for scene,case in data.items():
            print(scene,case.get('wall_ms',case.get('first_ms')),case.get('load'))
    write(a.out,out)
