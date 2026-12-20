"""Replay compiled Wave against two Cycles references and time the fixed-material control."""
import os
import sys
from pathlib import Path
from statistics import median
import json

checkout, source, dest, executable = [Path(v).resolve() for v in sys.argv[1:5]]
sys.path.insert(0,str(checkout/'bench/material_nodes'))
import animation
import replay
import render
import sequence_speed

if animation.lease() or int(Path(os.environ['NB_BENCH_LOCK']).read_text())!=os.getppid():
    raise RuntimeError('missing parent FIFO lease')
animation.BINARY=render.BINARY=executable
if 'check' in sys.argv[5:]:
    replay.replay(source, dest/'compiled', '1')
    rows=json.loads((dest/'compiled/comparison.json').read_text())
    print(sum(i['passed'] for i in rows),len(rows),'passed')
if 'time' in sys.argv[5:]:
    print(sequence_speed.measure(source,dest/'timing','1',2))
