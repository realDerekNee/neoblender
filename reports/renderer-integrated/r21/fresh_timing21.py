"""Fail closed on explicit reuse for paired timing, including legacy flag names."""
import functools
KEYS=('NB_STILL_EXACT_GUIDES','HB_STILL_EXACT_GUIDES')
def fresh(flags=None):
    out=dict(flags or {})
    for key in KEYS:
        if str(out.get(key,'0'))!='0':raise ValueError('ineligible exact guide reuse: '+key)
        out[key]='0'
    return out
def guard(lane):
    launch=lane.launch
    if getattr(launch,'fresh_still',False):return
    @functools.wraps(launch)
    def checked(folder,cmd,env=None,limit=None,stdin=None):
        return launch(folder,cmd,fresh(env),limit,stdin)
    checked.fresh_still=True
    lane.launch=checked
if __name__=='__main__':
    # Fake launch captures effective per-command flags, not ambient defaults.
    import types
    lane=types.SimpleNamespace(launch=lambda folder,cmd,env,limit,stdin:env)
    guard(lane); guard(lane)
    initial={'NB_OIDN_DEVICE':'metal'}
    actual=lane.launch(None,[],initial)
    assert all(actual[k]=='0' for k in KEYS) and initial=={'NB_OIDN_DEVICE':'metal'}
    for key in KEYS:
        for value in (1,'1',True,'yes'):
            try:lane.launch(None,[],{key:value})
            except ValueError:pass
            else:raise AssertionError((key,value))
    assert not any(int(x) for x in fresh(dict(zip(KEYS,('0',0)))).values())
    print('fresh prefilter policy: default, legacy, explicit zero, 8 rejections passed')
