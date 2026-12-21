"""Instrument the existing single-slot path. Captures have no effect on measured workload."""
from edit19 import *
path='crates/neoblender-render/src/video_temporal.rs'
trees={x['name']:x['tree'] for x in csv.DictReader((r/'stages.csv').open())}
def sensor(before):
    assert before.encode()==git('show',trees['older']+':'+path)
    assert 'VIDEO_LINEAR_DIR' not in before
    text=git('show','d5a4b617:'+path).decode()
    assert text.split('AnimSequenceRenderer::new_for_video(',1)[1].split(');',1)[0]==before.split('AnimSequenceRenderer::new_for_video(',1)[1].split(');',1)[0]
    return text
edit('candidate','sensor',{path:sensor})
assert (r/'series/sensor.patch').read_bytes()==(r.parent/'r18/series/sensor.patch').read_bytes()
