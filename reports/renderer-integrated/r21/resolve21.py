"""Keep integrated optional fields and bit packing. Give the R4 specialization a separate bank."""
import re
pattern=re.compile(r'(?ms)^<<<<<<< integrated\n(.*?)^\|\|\|\|\|\|\| base\n(.*?)^=======\n(.*?)^>>>>>>> studio\n')
def resolve(i,text):
    def join(match):
        ours,base,theirs=match.groups()
        if i==2:
            assert ours.startswith(base) and 'FC_RIG_FOG' in theirs
            return theirs+ours[len(base):]
        if i==3 and 'const WF_GROUPS' in ours:
            return 'const RIG_FOG: u32 = 4;\n'+ours
        if i==3 and 'wf_spec: (0..(' in ours:
            return ours+'        wf_rig: Default::default(),\n'
        if i==3 and 'let slots =' in ours:
            return ours.replace('let slots = if shade.lobe_limit != 0 {','''let slots = if variant == RIG_FOG {
            // Different shader even when its density field is homogeneous.
            let (bank, n) = if shade.lobe_limit != 0 {
                (2, 3 << 10)
            } else {
                (usize::from(shade.emitters), self.wf_spec.len())
            };
            self.wf_rig[bank].get_or_init(|| (0..n).map(|_| OnceLock::new()).collect())
        } else if shade.lobe_limit != 0 {''')
        if i==3 and 'let mut adaptive_gpu' in ours:
            return ours.replace('adaptive.map(|_| {','(adaptive.is_some() || camera.is_some()).then(|| {')
        assert not base and 'variance' in ours and 'beam' in theirs,(i,ours)
        return ours+theirs
    s,n=pattern.subn(join,text)
    assert n=={2:1,3:7,6:4,7:1}.get(i,0)
    if i==3:
        s=s.replace('    wf_packed: OnceLock<WfSlots>,','    wf_packed: OnceLock<WfSlots>,\n    wf_rig: [OnceLock<WfSlots>; 3],')
        pos=s.index('        let idx = (has_transparent as usize)',s.index('fn wf_spec('))
        a=s.index('        slots[idx]',pos)
        b=s.index('.map_err(|e| e.clone())',a)
        assert s[a:b].count('fog_mode,')==2
        s=s[:pos]+'''        let variant = fog_mode;
        if variant > RIG_FOG { return Err("unrecognized wavefront fog mode".into()); }
        let fog_mode = variant & 3;
'''+s[pos:a]+s[a:b].replace('fog_mode,','variant,')+s[b:]
    return s
