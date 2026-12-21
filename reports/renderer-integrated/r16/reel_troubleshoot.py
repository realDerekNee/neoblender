"""Keep the interrupted reference batch entirely outside the qualification pipeline."""
from audit_reel import *
import shutil

refdir = r / 'reel-quarantine'
origin = r / 'reel/base/control/movieRef1'
receipt = read(origin / 'request.json')
ticket = q['movieRef1']
assert ticket['rc'] != 0 and receipt['owner'] == ticket['owner'] not in good
assert receipt['head'] == trees['base']
log = (origin / 'run.log').read_text()
assert 'DISCARD' in log and 'unverified Blender activity' in log
assert not re.search(r'GPU Hang|kIOGPU|MTLCommandBufferError|CPU fallback|Metal retry', log)
source = r / 'reel/base/v13'
params = l.from_file(source, 'film')
assert sha(source / 'film.blend') == params['sha256']
metadata = [json.loads(row[len('CYCLESJSON '):]) for row in log.splitlines() if row.startswith('CYCLESJSON ')]
assert [e['frame'] for e in metadata] == [90,89,91,0,1,180] + list(range(2,28))
if '--save' in sys.argv:
    refdir.mkdir(exist_ok=False)
    rows = []
    for e in metadata:
        i = e['frame']
        l.check(e['transport'], params)
        assert e['device'] == e['transport']['metal'] and len(e['device']) == 1
        assert e['spp'] == 256 and not e['oidn']
        assert e['transport']['frame'] == i and e['transport']['seed'] == 587
        orig = Path(e['path'])
        assert orig == l.root / '.integrate/rr16/ram-input/untimed/film/r256' / ('%03d.png' % i)
        assert not orig.is_symlink() and orig.is_file()
        final = refdir / orig.name
        shutil.copyfile(orig, final)
        assert sha(orig) == sha(final)
        rows.append(dict(owner=ticket['owner'], frame=i, excluded=True, digest=sha(final)))
    table(rows, r/'reel-rejected-refs.csv')
    print('Quarantined', len(rows), 'frames. No eligible references restored.')
    sys.exit(0)

ref = {}
for e in csv.DictReader((r/'reel-rejected-refs.csv').open()):
    i = int(e['frame'])
    src = refdir / ('%03d.png'%i)
    assert e['owner'] == ticket['owner'] and e['excluded'] == 'True' and sha(src) == e['digest']
    ref[i] = src
ctrl, valid_refs, summary = controls()
assert summary['control_frames'] == 24 and len(valid_refs) == 0
def segments():
    for c in ctrl:
        yield from frames(c['movie'], c['stop']-c['first'])
def compare(name, stream):
    prev = None
    values = []
    count = 0
    for i, frame in enumerate(stream):
        count += 1
        if i>=24: continue
        with Image.open(ref[i]) as im:
            target = np.array(im.convert('RGB'))
        scores, prev = sample(frame, target, prev)
        values.append(dict(excluded=True, i=i, render=name, **scores))
    assert count == (24 if name=='cycles' else 181) and len(values) == 24
    return values

cy = compare('cycles',segments())
proof = [*cy]
stats = dict(cycles=pack(cy), valid_reference_frames=0, excluded=True, certified=False)
variants = []
seen = {}
for stage in trees:
    d = r/'reel'/stage/'film'
    if not (d/'temporal.json').exists() or read(d/'temporal.json')['owner'] not in good: continue
    z = movie(d,stage)
    variants.append(z)
    digest = z['sha']
    if digest not in seen:
        seen[digest] = compare(stage,frames(d/'temporal.mp4',181))
    scored = [dict(a,render=stage) for a in seen[digest]]
    proof.extend(scored)
    stats[stage] = pack(scored)
    assert stats[stage]['n']==24 and stats[stage]['pairs']==23
table(variants,r/'reel-variants.csv')
table(proof,r/'reel-rgb-diagnostic.csv')
write(stats,r/'reel-diagnostic.json')
summary.update(movie=variants[0],linear=False,certified=False,rgb_ok=False)
write(summary,r/'reel-results.json')
print('No score.',len(variants),'movies;',len(seen),'distinct hashes.', stats['cycles'],stats['base'])
