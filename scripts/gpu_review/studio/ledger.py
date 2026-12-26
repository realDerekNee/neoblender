"""Extract evidence from single-attempt captures, including interrupted arms."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

SCENES = dict(zip(
    'spring phone_dark monster classroom junk-shop perfume_glass barcelona-pavilion lone-monk racing-car scanlands speaker_light'.split(),
    'Spring|Phone|Monster|Classroom|Junk Shop|Perfume|Barcelona Pavilion|Lone Monk|Racing car|Scanlands|Speaker'.split('|')
))
HERE = Path(__file__).resolve().parent
STAGE = re.compile(r'NB_REVIEW_STAGE i=(\d+) label=(.*?) ms=([.\d]+)')
LIMIT = re.compile(r'NB_(?:REVIEW|OIDN)_LIMIT ms=([.\d]+)')
COMMANDS = re.compile(r'NB_REVIEW_COMMANDS count=(\d+) peak_ms=([.\d]+) submitted=(\d+)')


def evidence(path):
    out = []
    for log in sorted((path / 'tickets').glob('*/*.log')):
        txt = log.read_text(errors='replace')
        stages = STAGE.findall(txt)
        failures = LIMIT.findall(txt)
        if not failures:
            failures = re.findall(r'(?:out of budget|outside budget:)\s+([.\d]+) ms', txt)
        counters = COMMANDS.findall(txt)
        lease = log.with_name('lease.json')
        ticket = json.loads(lease.read_text()) if lease.exists() else {}
        row = dict(name=log.parent.name, log=log.name, pass_id=log.stem,
                   digest=hashlib.sha256(log.read_bytes()).hexdigest(), held=ticket.get('held'),
                   valid=ticket.get('valid'), competing=sorted(set(k for _,k in ticket.get('competitors', []))))
        row['guards'] = [dict(n=int(n), peak=float(ms), submitted=int(total)) for n,ms,total in counters]
        row['device'] = re.findall(r'NB_REVIEW_DEVICE rt=1 limit_ms=100 name=(.*?) registry=(\d+)', txt)
        row['detail'] = [line[:160] for line in txt.splitlines() if any(t in line for t in (
            'Ready for build', 'Ready to trace', 'Pipeline ', 'outside budget', 'over budget', 'NB_REVIEW_LIMIT',
            'NB_OIDN_LIMIT', 'nb: OIDN Metal', 'Metal command', 'GPU benchmark failed', 'Error: Python:'))][-12:]
        row['last'] = stages[-1] if stages else None
        row['limit_ms'] = [float(m) for m in failures]
        out.append(row)
    return out


def scene(root, key):
    path = root / key / 'capture'
    f = path / 'summary.json'
    m = json.loads(f.read_text()) if f.exists() else {}
    r = (m.get('rounds') or [{}])[0]
    roles = r.get('arms', {})
    target = json.loads((HERE.parent / 'scenes.json').read_text()).get(key, {})
    row = dict(scene=key, name=SCENES[key], status=m.get('status','pending'),
               res=target.get('res',[1280,720]), seed=r.get('seed'), cap=m.get('cap'), error=m.get('error'),
               boxes=r.get('boxes', []), crops=r.get('crops', []), transport=m.get('transport',{}),
               score=m.get('quality'), tickets=evidence(path), linear_pass=r.get('linear_pass'))
    if (path/'busy.json').is_file() and not list((path/'tickets').glob('*-candidate')) and (m.get('error') or '').endswith('no ticket requested'):
        row['status'] = 'busy_before_launch'
    row['revision'] = (m.get('revision') or m.get('revisions',{}).get('candidate',''))[:8]
    for side in ('cycles','candidate'):
        a = roles.get(side,{})
        dest = path / 'round-1' / side / 'frame.png'
        sha = hashlib.sha256(dest.read_bytes()).hexdigest() if dest.is_file() else None
        if sha and a.get('png_sha256') and a['png_sha256'] != sha:
            raise ValueError('film changed ' + str(dest))
        row[side] = dict(sha=sha, ok=bool(sha and sha==a.get('png_sha256') and a.get('status')=='captured'),
                         linear=a.get('linear',{}), mean=a.get('controls',{}).get('actual_mean_spp'))
    return row


def write(root):
    # Select a whole capture per scene. Never join arms from separate runs.
    chosen = root / 'captures.json'
    batches = json.loads(chosen.read_text()) if chosen.exists() else {}
    rows = []
    for key in SCENES:
        batch = batches.get(key, 'work')
        if not re.fullmatch(r'work(?:-[0-9a-f]{8})?', batch):
            raise ValueError('invalid batch')
        row = scene(root / batch, key)
        if batch != 'work' and batch != 'work-' + row['revision']:
            raise ValueError('wrong candidate revision '+key)
        rows.append(dict(row, batch=batch))
    (root/'ledger.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    with (root/'scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(('scene','revision','resolution','seed','cap','cycles_complete','neo_complete','cycles_noise_pct',
                    'neo_noise_pct','cycles_nrmse_pct','neo_nrmse_pct','neo_energy_pct','neo_worst_rgb_pct',
                    'quality_pass','stopped_ms','state','contested_tickets','candidate_stages','error','candidate_stop_command','cycles_mean_spp','neo_mean_spp'))
        for r in rows:
            a,b=r['cycles'],r['candidate']
            w.writerow([r['name'],r['revision'],'x'.join(map(str,r['res'])),r['seed'],r['cap'],a['ok'],b['ok'],
                        *(side['linear'].get(k) for k in ('noise_pct','nrmse_pct') for side in (a,b)),
                        b['linear'].get('bias_pct'),b['linear'].get('worst_pct'),r['score'],
                        '|'.join(str(ms) for t in r['tickets'] for ms in t['limit_ms']),r['status'],
                        '|'.join(t['name'] for t in r['tickets'] if t['competing']),
                        '|'.join(t['last'][1] for t in r['tickets'] if t['last'] and t['limit_ms']),
                        (r['error'] or '').split(', see /')[0],
                        '|'.join(t['last'][0] for t in r['tickets'] if t['name'].endswith('-candidate')
                                 and t['last'] and t['limit_ms'] and float(t['last'][2])==t['limit_ms'][0]),
                        a['mean'], b['mean']])


if __name__ == '__main__':
    write(Path(sys.argv[1]))
