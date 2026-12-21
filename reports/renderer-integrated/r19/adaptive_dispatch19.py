"""Validate coverage and count command submissions on fixed and varying row schedules."""
from math import isfinite
def audit_dispatch(t,group_counts):
    group=t['sample_group']
    assert len(t['trace_ms'])==len(t['ms'])==3 and group>=1 and t['spp']%group==0
    groups=t['spp']//group
    if 'submission_ms' not in t:
        raise ValueError('no per-command evidence')
    measured=t['submission_ms']
    assert all(isfinite(v) and v>0 for v in measured)
    # Studio raw reports only a frame-level resolve clock, if present.
    extra=int(bool(t.get('deferred',False))) if 'deferred' in t else int(any(v>0 for v in t['resolve_ms']))
    if t['stages']>1:assert not extra
    counts=t.get('wave_bands_per_group') or [t['wave_bands']]*sum(group_counts)
    assert len(group_counts)==3 and 1<=min(group_counts)<=max(group_counts)<=groups
    assert len(counts)==sum(group_counts) and min(counts)>0 and max(counts)==t['wave_bands']
    rows=t.get('wave_rows')
    pos=0;frames=[]
    for i in range(3):
        start=pos
        for n in counts[sum(group_counts[:i]):sum(group_counts[:i+1])]:
            if rows is not None:
                assert 0<min(rows[pos:pos+n])<=max(rows[pos:pos+n])<=t['wave_capacity_rows']
                assert sum(rows[pos:pos+n])==t['height']
            pos+=n+extra
        part=measured[start:pos]
        assert len(part)==pos-start
        frames.append(dict(frame=i,submissions=len(part),longest=max(part),gpu=sum(part)))
    assert pos==len(measured) and (rows is None or len(rows)==pos)
    return frames
