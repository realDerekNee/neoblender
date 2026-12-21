"""Isolate the material module import. Factory scene only, no Metal and no benchmarking."""
import sys,os,tempfile,runpy
from pathlib import Path
root=Path.cwd()
candidate=root/'.integrate/bistro14'
after=sys.argv[-1]=='after'
assert after or sys.argv[-1]=='before'
check=runpy.run_path(str(candidate/'scalar_check.py'))['check']
if after:os.chdir(candidate)
with tempfile.TemporaryDirectory(dir=candidate) as folder:
    try:check(folder)
    except AssertionError:
        if after:raise
        print('EXPECTED_BASELINE_FAILURE')
    else:
        assert after
        print('CANDIDATE_PASS')
