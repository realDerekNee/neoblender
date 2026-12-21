"""Check the FREEZE-2 handoff and verify that the entire first handoff is unchanged."""
import csv, hashlib, json, math, subprocess
from datetime import datetime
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
    # This check covers the complete first package in Git, including paths omitted by sparse checkout.
    subprocess.run(['git','diff','--quiet','5118865f','HEAD','--',prefix],check=True)
    old=doc(first/'results.json')
    assert old['final_build']['commit']==old['suite']['build']==frozen
    assert all((root/f).read_text().strip()==trial for f in ['freeze.txt','revision.txt'])
    assert subprocess.check_output(['git','show','-s','--format=%s',trial]).startswith(b'FREEZE-2 ')
    assert subprocess.check_output(['git','merge-base','--is-ancestor',trial,'HEAD'])==b''
    base='c4b840b8a286efbecc8741a71e33ff028aaf8590'
    subdir='reports/renderer-integrated/r14/final2/final/'
    def baseline(k):
        return subprocess.check_output(['git','show',base+':'+subdir+k])
    reg=doc(second/'registry.json')
    assert reg['head']==trial and reg['blind_spp']==dict(cycles=32,instanced=12,production=32)
    candidate=doc(second/'regression.json')
    assert candidate['first']==frozen and candidate['second']==trial and candidate['eligible'] is False
    for path,checksum in candidate['input_sha256'].items():
        original=Path(path)
        before=(baseline if 'final2' in original.parts else previous)(original.name)
        assert hashlib.sha256(before).hexdigest()==checksum,path
    for name in ('regression.json','regression.csv','internal.json','registry.json','verified.json'):
        assert (second/name).read_bytes()==baseline(name),name
    for name,n in [('tickets.csv',11),('summary.csv',11),('queue.log',40),('fifo-receipts.log',20)]:
        assert (second/name).read_bytes().splitlines()[:n]==baseline(name).splitlines()[:n],name
    assert not doc(second/'errors.json') and doc(second/'internal.json') is None
    prev,cur=[rows(x/'summary.csv') for x in (first,second)]
    assert len(prev)==len(cur)==14 and len({r['scene'] for r in cur})==14
    assert [r['scene'] for r in prev]==[r['scene'] for r in cur]==reg['suite']+reg['untuned']
    article=(root/'REPORT.md').read_text()
    for table,tag,win in ((prev,frozen,4),(cur,trial,5)):
        assert all(r['head']==tag for r in table)
        assert sum(r['certified']=='True' for r in table)==6 and sum(float(r['ratio'] or 0)>1 for r in table)==win
        for row in table[:10]:
            if row['certified']=='False':
                assert not any(row[k] for k in ('cycles_ms','neo_ms','ratio'))
                continue
            value=f"{float(row['cycles_ms'])/1000:.4f} / {float(row['neo_ms'])/1000:.4f}"
            mult=f"{float(row['ratio']):.3f}×"
            assert any(value in ln and mult in ln and row['name_en'] in ln.replace('手机','Phone').replace('音箱','Speaker')
                       for ln in article.splitlines()),row['scene']
    certified={row['scene'] for row in cur if row['certified']=='True'}
    assert certified=={row['scene'] for row in prev if row['certified']=='True'}==set(doc(second/'verified.json'))
    assert {row['scene'] for row in rows(second/'certified.csv')}==certified
    assert certified=={'spring','junk','phone_dark','speaker_light','classroom','monster'}
    assert all(row['build']==trial for name in ['certified.csv','product-png.csv','paired-png.csv','controls.csv','projects.csv']
               for row in rows(second/name))
    events=rows(second/'tickets.csv')
    keys=['lone-monk','barcelona-pavilion','racing-car','scanlands']
    assert [t['scene'] for t in events]==reg['suite']+keys
    assert {t['scene'] for t in events if t['clean_ticket']=='False'}=={'film','volume','scanlands','racing-car'}
    assert len((second/'fifo-receipts.log').read_text().splitlines())==2*len(events)
    end=reg['start']
    for t in events:
        start,take,leave,done=[datetime.fromisoformat(t[k]).timestamp() for k in ('request','take','end','return')]
        assert end<=start<=take<leave<=done<=reg['stop']
        assert 0<int(t['fifo_wall_s'])<570 and t['head']==trial
        assert leave-take==int(t['held_s'])<570
        end=done
    a=doc(second/'results.json')
    assert a['status']=='incomplete' and a['final_build']['commit']==a['suite']['build']==trial
    assert not a['holdout_win'] and a['final_build']['branch']=='explore/renderer-integrated'
    assert a['suite']['source']==subdir+'summary.csv'
    master=(root/'README-DATA.md').read_text()
    assert trial in master and frozen[:8] not in master and 'FREEZE-2' in master and '../final/' not in master
    cards=a['suite']['scenes']
    fields=rows(second/'readme-scenes.csv')
    assert len(fields)==len(cards)==len({c['id'] for c in cards})==10
    assert [c['id'] for c in cards]==['monster','classroom','spring','junkshop','perfume','phone',
                                      'barcelona-pavilion','lone-monk','racing-car','scanlands']
    assert sum(r['untuned'] for r in cards)==4 and sum(r['x'] is not None for r in cards)==5
    assert sum(bool(r['x'] and r['x']>1) for r in cards)==5
    cells=[[col.strip() for col in ln.strip('|').split('|')] for ln in master.splitlines() if ln.startswith('|')]
    assert len(cells)==18
    for card,field,display in zip(cards,fields,cells[2:12],strict=True):
        path,idx=card['source'].rsplit(':',1)
        record=cur[int(idx)-2]
        assert path==subdir+'summary.csv' and field['id']==card['id']==record['id']
        assert card['source']==field['source']==record['source'] and display[-1]==idx
        assert card['build']==field['build']==record['head']==trial
        assert card['untuned']==(record['untuned']=='True') and field['untuned']==record['untuned']
        assert card['result']==field['result']==record['result']
        assert display[:3]==[card['en'],card['detail_zh'],'是' if card['untuned'] else '否']
        assert all(field[k]==a['final_build'][k] for k in ('machine','blender','threshold'))
        if card['x'] is None:
            assert record['certified']=='False' and display[3:5]==['—','—'] and '×' not in display[5]
            assert all(card[k] is None and not field[k] for k in ('x','cycles_s','neo_s'))
            assert not any(record[k] for k in ('cycles_ms','neo_ms','ratio'))
            continue
        assert record['certified']=='True' and not card['untuned']
        assert math.isclose(card['x'],card['cycles_s']/card['neo_s'],rel_tol=1e-12)
        assert display[3:6]==[f"{card['cycles_s']:.4f}",f"{card['neo_s']:.4f}",f"{card['x']:.3f}×"]
        for k in ('x','cycles_s','neo_s'):
            assert float(field[k])==card[k]
        assert float(record['ratio'])==card['x']
        for k in ('cycles','neo'):
            assert math.isclose(float(record[k+'_ms'])/1000,card[k+'_s'],rel_tol=1e-12)
    audit=doc(second/'holdout-audit.json')
    assert audit['freeze']==trial and audit['approved_by']=='DK' and audit['attempt']==2
    assert audit['original_ten_unchanged'] and audit['baseline_report']==base
    assert audit['queue_prefix_sha256']==hashlib.sha256(baseline('queue.log')).hexdigest()
    assert audit['finish']==events[-1]['return'] and audit['start']==events[10]['take']
    assert audit['fifo_held_s']==sum(int(x['held_s']) for x in events[10:])
    provenance={r['scene']:r for r in rows(first/'holdout.csv')}
    holdout=rows(second/'holdout.csv')
    for event,csvrow,row,display in zip(events[10:],holdout,audit['scenes'],cells[-4:],strict=True):
        key=row['scene']
        assert csvrow['scene']==event['scene']==key and row['pid']==event['pid']
        assert row['status']==int(event['return_code']) and row['build']==csvrow['build']==trial
        assert row['backend']=='instanced' and row['neo_spp']==12 and row['cycles_spp']==32
        assert not row['certified'] and row['x'] is None and not csvrow['x']
        assert row['source_sha256']==provenance[key]['source_sha256']==csvrow['source_sha256']
        assert display[0]==next(c['en'] for c in cards if c['id']==key)
        assert display[1]==f"{row['cycles_observed_s']:.4f}"
        assert (second/row['evidence']).is_file()
        for field,val in row.items():
            assert csvrow[field]==('' if val is None else str(val)),field
        if row['status']==0:
            assert row['neo_observed_s']>0 and row['neo_noise_pct']>row['cycles_noise_pct']
            assert abs(row['neo_bias_pct'])>2 and row['neo_worst_pct']>3
            assert display[2:]==[f"{row['neo_observed_s']:.4f}",f"{row['cycles_noise_pct']:.3f} / {row['neo_noise_pct']:.3f}",
                                  f"{row['neo_bias_pct']:.3f}%".replace('-','−'),f"{row['neo_worst_pct']:.3f}%"]
        else:
            assert row['neo_observed_s'] is None and row['reason'].startswith('未测完')
            assert display[2:]==['—']*4
    files=['results.json','summary.csv','tickets.csv','holdout.csv','holdout-audit.json','readme-scenes.csv','verified.json',
           'certified.csv','controls.csv','projects.csv','paired-png.csv','product-png.csv','HOLDOUT.md']
    package={k:hashlib.sha256((second/k).read_bytes()).hexdigest() for k in files}
    summary=dict(freeze=trial,source=subdir+'results.json',selection='DK',attempt=2,sha256=package,
                 archived_first=dict(freeze=frozen,unchanged_since='5118865f',sha256=hashes),
                 internal=dict(rows=10,certified=6,faster=5),readme_rows=len(cards),certified=5,faster=5,
                 holdout_pairs=sum(r['neo_observed_s'] is not None for r in audit['scenes']),
                 holdout_unfinished=[r['scene'] for r in audit['scenes'] if r['status']!=0],
                 holdout_certified=0,holdout_win=False,stopped=audit['finish'],status=a['status'],combined_ratio=None)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
