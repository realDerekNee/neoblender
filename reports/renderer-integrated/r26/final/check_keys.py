"""Recompute the Studio journal keys locally. Reads JSON metadata, never reference films.

python3 check_keys.py SNAPSHOT.json KIT_DIR [KIT_DIR ...]
SNAPSHOT: revision, at, studio (.audit/host.json), studio_check (generation journal's studio)
and entries (REFERENCES.json rows with scene, frame and key). Do not publish host metadata.
"""
import sys, json, subprocess, os
from pathlib import Path

CHECK = """
import sys, json
from pathlib import Path
sys.path.insert(0, 'bench/unified')
import engine, plan, reference_cache, run

root = Path.cwd()
profile = json.load(sys.stdin)
studio = profile['studio']
assert plan.checksum(studio) == profile['studio_check']
keys = {}
for job in plan.sequence()['development']:
    for n in plan.quality_frames(job):
        f = engine.Frame(job, n, root, root, None, Path('none'), root/'inputs')
        entry = reference_cache.Entry(Path('no_io'), f, studio)
        assert entry.key == plan.checksum(reference_cache.fingerprint(f, studio))
        keys[f.label] = entry.key
revision = run.source_tree()
print(json.dumps([revision, keys]))
"""

def main():
    snap = json.loads(Path(sys.argv[1]).read_text())
    expected = {f"{row['scene']}-{row['frame']:03d}": row['key'] for row in snap['entries']}
    assert len(snap['entries']) == len(expected) == len(set(expected.values())) == 32
    assert sum(k.startswith('film-') for k in expected) == 19
    versions = []
    for folder in sys.argv[2:]:
        rev, computed = json.loads(subprocess.check_output(
            [sys.executable, '-B', '-c', CHECK], cwd=folder,
            input=json.dumps(snap), text=True, env=dict(os.environ, PYTHONPATH=os.getenv('CHILD_GUARD', ''), PYTHONDONTWRITEBYTECODE='1')))
        assert computed == expected, (rev, [k for k in computed if expected.get(k) != computed[k]])
        versions.append(rev)
    assert versions[0] == snap['revision']
    print(json.dumps(dict(source='Studio R26 REFERENCES.json + .audit/host.json + generator identity',
                          at=snap['at'], revisions=versions, static=13, film=19, identical=32,
                          mode='Metadata comparison only. Does not assert completion of renders.',
                          shared=expected), indent=2))

if __name__ == "__main__":
    main()
