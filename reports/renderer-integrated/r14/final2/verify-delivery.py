"""Check the selected README as a unit and preserve the rejected candidate independently."""
import csv, hashlib, json, math, re, subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
first=root.parent/'final'
second=root/'final'
frozen='556902f7f6995a235da414600b6c153308e971a6'
trial='9ef956ac45db03830974ec944cadf104a9fc4a34'
prefix='reports/renderer-integrated/r14/final/'
def doc(p):return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def previous(k):return subprocess.check_output(['git','show','5118865f:'+prefix+k])
def main():
    assert __debug__
    hashes={}
    for k in ['results.json','readme-scenes.csv','summary.csv','verified.json','README-DATA.md','holdout.csv','tickets.csv','queue.log']:
        original=previous(k)
        committed=subprocess.check_output(['git','show','HEAD:'+prefix+k])
        assert committed==original,k
        if (first/k).is_file():
            assert (first/k).read_bytes()==original,k
        else:
            # A sparse checkout can omit the archived log, never the live Mac mini copy.
            assert root==Path(prefix).resolve().parent/'final2' and k=='queue.log'
            assert subprocess.check_output(['git','ls-files','-t','--',prefix+k]).startswith(b'S ')
        hashes[k]=hashlib.sha256(original).hexdigest()
    a=doc(first/'results.json')
    assert a['status']=='incomplete' and a['final_build']['commit']==a['suite']['build']==frozen
    assert not a['holdout_win'] and a['final_build']['branch']=='explore/renderer-integrated'
    prev,cur=[rows(x/'summary.csv') for x in (first,second)]
    assert len(prev)==len(cur)==14 and len({r['scene'] for r in cur})==14
    assert [r['scene'] for r in prev]==[r['scene'] for r in cur]
    master=(root/'README-DATA.md').read_text()
    assert frozen in master and trial[:8] not in master and '冻结版 1' in master
    assert [line.replace('](../final/','](') for line in master.splitlines() if line.startswith('|')]==[
        line for line in (first/'README-DATA.md').read_text().splitlines() if line.startswith('|')]
    cards=a['suite']['scenes']
    fields=rows(first/'readme-scenes.csv')
    assert len(fields)==len(cards)==len({c['id'] for c in cards})==10
    assert sum(r['untuned'] for r in cards)==4 and sum(r['x'] is not None for r in cards)==5
    assert sum(bool(r['x'] and r['x']>1) for r in cards)==4
    for card,field in zip(cards,fields,strict=True):
        path,idx=card['source'].rsplit(':',1)
        record=prev[int(idx)-2]
        assert path==prefix+'summary.csv' and field['id']==card['id']==record['id']
        assert card['source']==field['source']==record['source']
        assert card['build']==field['build']==record['head']==frozen
        assert card['untuned']==(record['untuned']=='True') and field['untuned']==record['untuned']
        assert card['result']==field['result']==record['result']
        if card['x'] is None:
            assert card['cycles_s'] is None and card['neo_s'] is None and record['certified']=='False'
            assert not field['x'] and not field['cycles_s'] and not field['neo_s']
            continue
        assert record['certified']=='True' and not card['untuned']
        assert math.isclose(card['x'],card['cycles_s']/card['neo_s'],rel_tol=1e-12)
        for k in ('x','cycles_s','neo_s'):
            assert float(field[k])==card[k]
        assert float(record['ratio'])==card['x']
        for k in ('cycles','neo'):
            assert math.isclose(float(record[k+'_ms'])/1000,card[k+'_s'],rel_tol=1e-12)
    candidate=doc(second/'regression.json')
    assert candidate['first']==frozen and candidate['second']==trial and candidate['eligible'] is False
    assert not doc(second/'errors.json') and doc(second/'internal.json') is None
    for path,hash_ in candidate['input_sha256'].items():
        original=Path(path)
        file=(second if 'final2' in original.parts else first)/original.name
        if file.is_file():data=file.read_bytes()
        else:
            assert file.parent==first and root==Path(prefix).resolve().parent/'final2'
            assert subprocess.check_output(['git','ls-files','-t','--',prefix+file.name]).startswith(b'S ')
            data=previous(file.name)
        assert hashlib.sha256(data).hexdigest()==hash_,file
    events=rows(second/'tickets.csv')
    assert len(events)==10 and {item['scene'] for item in events}=={r['scene'] for r in cur[:10]}
    assert all(0<int(t['fifo_wall_s'])<570 and t['head']==trial for t in events)
    assert {t['scene'] for t in events if t['clean_ticket']=='False'}=={'film','volume'}
    assert all(not r['owner'] and not r['ratio'] and r['result']=='封存' for r in cur[10:])
    article=(root/'REPORT.md').read_text()
    for table,tag,passed,win in ((prev,frozen,6,4),(cur,trial,6,5)):
        assert all(r['head']==tag for r in table)
        assert sum(r['certified']=='True' for r in table)==passed and sum(float(r['ratio'] or 0)>1 for r in table)==win
        for row in table[:10]:
            if row['certified']=='False':
                assert not any(row[k] for k in ('cycles_ms','neo_ms','ratio'))
                continue
            value=f"{float(row['cycles_ms'])/1000:.4f} / {float(row['neo_ms'])/1000:.4f}"
            mult=f"{float(row['ratio']):.3f}×"
            assert any(value in ln and mult in ln for ln in article.splitlines())
    summary=dict(freeze=frozen,source=prefix+'results.json',unchanged_since='5118865f',
                 sha256=hashes,readme_rows=len(cards),certified=5,faster=4,holdout_pairs=0,
                 status=a['status'],combined_ratio=None)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
