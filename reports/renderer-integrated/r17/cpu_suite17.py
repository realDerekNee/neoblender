"""All Rust tests on a fresh export with only the older CPU correction atop the proposal."""
from checks import *
index=w/'ram-input/regression/cpucheck'
assert (index/'render-test').exists()
ROOT=index
test.__globals__['ROOT']=ROOT
test('workspace-cpucheck',['cargo','test','--release','--workspace','--features','neoblender-render/huge-scenes,neoblender-render/bench-linear','--locked','--offline','--no-fail-fast','-j3','--','--test-threads=1'],135)
for run in range(4):
    for ver,s in [('aux',index.parent/'aux/render-test'),('cpucheck',index/'render-test')]:
        test('history-'+ver+'-'+str(run),[s,'tests::core_animation_audit','--exact','--ignored','--nocapture','--test-threads=1'],18,NB_RENDER_CORE='1')
