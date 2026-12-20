"""Record exact object IDs and independent Git merge previews. Never update a worktree or a branch."""
import subprocess as sp,sys,re,json,csv
from pathlib import Path
def git(*args):
    return sp.check_output(['git',*args],text=True).strip()
assert git('branch','--show-current')=='explore/renderer-integrated'
out=Path('../../neoblender-renderer/integrated/r14/candidates')
for line in sys.argv[1:]:
    assert re.fullmatch('[a-zA-Z0-9._/-]+',line) and '..' not in line
    sha=git('rev-parse','origin/'+line)
    head=git('rev-parse','HEAD')
    base=git('merge-base',head,sha)
    folder=out/(line.replace('/','-')+'-'+sha[:8])
    if (folder/'state.json').exists():
        print(line,sha[:8],'already archived')
        continue
    folder.mkdir(exist_ok=False,parents=True)
    candidate=base+'..'+sha
    paths=git('diff','--name-only',candidate).splitlines()
    reports=[name for name in paths if name.lower().endswith(('.md','.rst'))]
    commits=git('log','--reverse','--format=%H%x09%s',candidate).splitlines()
    changes=[x for x in paths if not x.startswith(('reports/','docs/'))]
    state=dict(branch=line,tip=sha,local=head,merge_base=base,commits=commits,files=paths,code=changes,reports=reports)
    result=sp.run(['git','merge-tree','--write-tree','--name-only',head,sha],capture_output=True,text=True)
    assert result.returncode in (0,1),result.stderr
    conflict=result.stdout.split('\n\n')[0].strip().splitlines()[1:]
    assert bool(conflict)==bool(result.returncode)
    state.update(conflicts=conflict,clean=not conflict,merged=False)
    (folder/'merge-tree.txt').write_text(result.stdout)
    (folder/'stat.txt').write_text(git('diff','--stat',candidate)+'\n')
    with (folder/'inspection.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['sha','subject','code_files','conflicts_against_integrated','local_10_scene_evidence'])
        for item in commits:
            rev,subject=item.split('\t',1)
            files=git('diff','--name-only',rev+'^',rev).splitlines()
            preview=sp.run(['git','merge-tree','--write-tree','--name-only',head,rev],capture_output=True,text=True)
            assert preview.returncode in (0,1)
            affected=[file for file in files if not file.startswith(('reports/','docs/'))]
            w.writerow([rev,subject,','.join(affected),','.join(preview.stdout.split('\n\n')[0].strip().splitlines()[1:]),'missing' if affected else 'no code'])
    state['report_blobs']={name:git('rev-parse',sha+':'+name) for name in reports}
    (folder/'state.json').write_text(json.dumps(state,indent=2,ensure_ascii=False)+'\n')
    print(line,sha[:8],len(commits),'commits,',len(changes),'non-doc paths',len(conflict),'conflicts')
