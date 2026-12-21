from checks import *
test('python-recheck',['/bin/zsh',str(o.parent/'python17.sh')],60)
for name in ['base','transmission','directional','emit','aux']:
    s=w/'ram-input/regression'/name/'render-test'
    if not s.exists():continue
    for key,case in [('crop','gpu_matches_cpu_in_a_window'),('history','core_animation_audit')]:
        if name=='aux' and key=='history':continue
        opts=['--ignored'] if key=='history' else []
        test(key+'-'+name,[s,'tests::'+case,'--exact','--nocapture','--test-threads=1',*opts],20,**({'NB_RENDER_CORE':'1'} if opts else {}))
