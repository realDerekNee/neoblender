"""Inspect published usage metadata only. Do not read project contents before freeze."""
import subprocess as s,re,pathlib,os,csv
from pathlib import Path
r=Path(__file__).resolve().parent
relevant=r'^origin/(render-studio|explore/(renderer-.*|production-.*|huge-.*|physics-.*|material-.*|first-.*|video-.*|volume-.*|lagging-.*))$'
pattern=r'white[ _-]?lands|blender-splash-3-2|(^|[^a-z])gaku([^a-z]|$)|overgrown|red[ _-]?autumn[ _-]?forest|blender-(4\.0|5\.3|2\.91)-splash'
refs=s.check_output(['git','for-each-ref','--format=%(refname:short)','refs/remotes/origin'],text=True).splitlines()
with (r/'sealed-scan.csv').open('x') as fp:
 out=csv.writer(fp,lineterminator='\n')
 out.writerow(['branch','sha','files_matching'])
 for ref in refs:
    if not re.match(relevant,ref):continue
    sha=s.check_output(['git','rev-parse',ref],text=True).strip()
    q=s.run(['git','grep','--threads=1','-ilE',pattern,sha,'--','*.md','*.py','*.rs','*.metal','*.sh','*.csv','*.toml'],text=True,stdout=s.PIPE)
    assert q.returncode in (0,1)
    matches=q.stdout.strip().splitlines()
    if matches:print(ref,len(matches),matches[:4])
    out.writerow([ref,sha,len(matches)])
    fp.flush()
