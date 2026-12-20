"""No processes launched. Check that no standard benchmark can enter the diagnostic-only client."""
from pathlib import Path
import sys,os,json
from nonscore12 import api,permitted
def simulation():
    positive=[
      ['.integrate/r1-r12/.audit/candidate','inputs','out','metal'],
      ['.integrate/motion12/upstream/video-10x-motion','integrated.json','out'],
      ['target/intbin12/production',json.dumps(dict(spp=2,tag='hop_count',name='monster'))],
      ['.integrate/hop12/target/release/examples/production',json.dumps(dict(spp=2,tag='hop_cut',name='monster'))]]
    b=['/Applications/Blender.app/Contents/MacOS/Blender','-b','-P']
    positive+=[b+['bench/production/capture.py','--','{}'],b+['bench/production/cycles.py','--','{"ref":true}']]
    negative=[['target/intbin12/gpu_bench','still','perfume_glass.nb','1280','720','640','4','out'],
              ['target/intbin12/production',json.dumps(dict(spp=64,tag='neo_64',name='monster'))],
              ['target/intbin12/production',json.dumps(dict(spp=104,tag='neo_104',name='classroom'))],
              ['target/intbin12/neoblender','eval','film.nb'],
              ['target/intbin12/volume_frames','out'],
              b+['bench/production/cycles.py','--','{"ref":false}'],
              b+['bench/caustics/cycles.py','--','water','dst','cycles','dst','scene'],
              b+['bench/core/paired_cycles.py','--','timed'],
              ['target/intbin12/gpu_bench','still','water.nb','640','360','3072','3','out']]
    for test in positive:assert permitted(test),test
    for test in negative:assert not permitted(test),test
    print(len(positive),'non-timed probes allowed,',len(negative),'timed commands forbidden')
if __name__=='__main__':simulation()
