"""Audit group schedules using the achieved histogram, packed slots and row occupancy."""
from math import ceil,isfinite
def audit_dispatch(t):
    a=t['adaptive']
    w,h,g=t['width'],t['height'],t['sample_group']
    assert len(t['trace_ms'])==len(t['ms'])==len(a['frames'])==3 and g>=1
    measured=t['submission_ms']
    assert all(isfinite(x) and x>0 for x in measured)
    extra=int(any(t['resolve_ms']))
    if t['stages']>1:assert not extra
    counts=t.get('wave_bands_per_group')
    rows=t.get('wave_rows')
    widths=t.get('wave_active_widths')
    if counts:
        assert len(rows)==sum(counts) and min(counts)>0 and max(counts)==t['wave_bands']
        if widths: assert len(widths)==len(counts)
    else:assert t['stages']==1 and not rows and not widths
    ng=pos=ir=0
    frames=[]
    for index,f in enumerate(a['frames']):
        start=pos
        slots=f.get('packed_slots',0)
        groups=f['max']//g
        if slots:
            end=f['packed_from']
            assert w%8==h%8==end%g==0 and a['pilot']<=end<f['max']-g
            assert 0<slots*64<=w*h
            assert sum(max(0,(i-end)//g)*n for i,n in enumerate(f['histogram']))==slots*64
            groups=end//g+1
        for j in range(groups):
            packed=bool(slots and j==groups-1)
            height=ceil(slots/(w//8))*8 if packed else h
            nb=counts[ng] if counts else 1
            lengths=rows[ir:ir+nb] if rows else [height]
            assert len(lengths)==nb and sum(lengths)==height and min(lengths)>0
            active=widths[ng] if widths else []
            if active:
                assert not packed and j*g>=a['pilot']
                assert len(active)==ceil(h/8) and min(active)>=0 and max(active)<=w
                assert sum(active[y//8] for y in range(h))==sum(f['histogram'][j*g+1:])
            y=0
            for size in lengths:
                pixels=sum(active[k//8] for k in range(y,y+size)) if active else size*w
                if counts:
                    assert size<=t['wave_capacity_rows']
                    assert pixels*g<=t['wave_capacity_paths']
                y+=size
            ng+=1;ir+=nb;pos+=nb+extra
        part=measured[start:pos]
        assert len(part)==pos-start
        frames.append(dict(frame=index,submissions=len(part),longest=max(part),gpu=sum(part),groups=groups,
                         packed=slots,actual=f['mean'],peak=f['max']))
    assert pos==len(measured) and (not counts or ng==len(counts))
    return frames
