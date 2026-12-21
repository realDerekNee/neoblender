from checks import *
s=w/'ram-input/regression/cpucheck/render-test'
assert s.exists()
test('crop-cpucheck',[s,'tests::gpu_matches_cpu_in_a_window','--exact','--nocapture'],16)
test('render-cpucheck',[s,'--test-threads=1'],70)
test('history-cpucheck',[s,'tests::core_animation_audit','--exact','--ignored','--nocapture','--test-threads=1'],30,NB_RENDER_CORE='1')
