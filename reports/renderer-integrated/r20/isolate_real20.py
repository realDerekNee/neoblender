"""Keep both seeds of adjacent real-scene builds on one lease. Never reuse a foreign export."""
from common20 import *
label,task,scene,block=sys.argv[1:]
assert scene in ('monster','classroom') and task=='isolate_real20' and label==scene+block
order0=l.read(r/'real-order.json')[block]
assert (w/'current').read_text().strip()==stages['candidate'] and len(order0) in (5,6)
for arm in order0:
    assert (w/'bridges'/arm/'target/release/examples/instanced').resolve()==bind(arm,'instanced')
    assert (w/'bridges'/arm/'target/release/libnbmesh.dylib').resolve()==bind(arm,'libnbmesh.dylib')
data=(r/'duo20.py').read_text()
# Use the same scene-owned settings and independent native 256 protection as the raw pilot.
if scene=='classroom':
    trial=r/'evidence/classRaw'
    assert not l.read(trial/'manifest.json')['rc']
    spec=(r/'protected20.py').read_text()
    exec(spec[spec.index('original=w/'):spec.index("if args[0]=='spring':")])
    guard_flags=flags
    data=data.replace("cmd=args+['-P',tree/'bench/huge'/script,'--',json.dumps(config)]",
        """cmd=args+['-P',shim if script=='project.py' else tree/'bench/huge'/script,'--',json.dumps(config)]
    if script=='project.py':flags.update(guard_flags)""")
    data=data.replace("    p=l.launch(folder,cmd,flags)",'    p=l.launch(folder,cmd,flags)\n    if script=="project.py":evidence(p,config,folder)')
    assert 'flags.update(guard_flags)' in data
base=data.index("        compat=tree/")
high=data.index("        retire(out/ctag/")
prefix=data[:base].replace("if num==1 and not suffix:display_linear(ref,folder)","if num==1 and arm==order0[0]:display_linear(ref,folder)")
capture=data[base:data.index('            # Alternate arm order')]
capture=capture.replace("f'{num}-capture","f'{num}-{arm}-capture")
blockbody='\n'.join(('    '+line if line else '') for line in capture.splitlines())
post=data[data.index("                ntag='post'+str(num)+suffix"):data.index('            tree,prog,meta=previous')]
code=prefix+'''        previous=tree,prog,meta
        order=list(order0) if num==1 else list(reversed(order0))
        assert not st["compositor"] and len(layers)==1
        old=cached_reference(c)
        assert old
        for arm in order:
            if arm!=order[0]:time.sleep(1)
            assert l.timeleft()>49 and shutil.disk_usage(ram).free>8*2**30
            tree=w/'bridges'/arm
            prog=bind(arm,'instanced')
            meta=dict(previous[2],stage=arm,tree=l.head,binary=l.digest(prog),arm_order=order)
            suffix='-'+arm
'''+blockbody+'\n'+post+'''        tree,prog,meta=previous
        bind(stage,'instanced')
'''+data[high:]
code=code.replace("            one,two=[l.read(out/f'quality-{i}.json') for i in (1,2)]\n            assert one['reference']==two['reference'] and one['tree']==two['tree']",'''            for arm in order0:
                one,two=[l.read(out/f'quality-{i}-{arm}.json') for i in (1,2)]
                assert one['reference']==two['reference'] and one['tree']==two['tree']==stages[arm]''')
assert "one,two=[l.read(out/f'quality-{i}-{arm}.json')" in code
sys.argv=[__file__,label,task,scene,'candidate','17431','7927']
exec(compile(code,'paired_real','exec'),dict(globals(),__name__='__main__'))
