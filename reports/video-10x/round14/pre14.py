"""Optional raw-light history, always after reading the actual current-path counts."""


def add(core, p, edit, replace):
    shader = core / "metal_temporal.metal"
    m = shader.read_text().split("// Only the unfiltered radiance,")[0]
    shader.write_text(m + (p / "prefix.metal").read_text())
    module = core / "metal_temporal.rs"
    s = module.read_text()
    s = s.replace("sums: Option<[Buffer; 3]>,", "sums: Option<[Buffer; 2]>,\n    prior_view: Option<View>,")
    s = edit(s, "sums: None,", "sums: None,\n            prior_view: None,")
    s = replace(
        s,
        "        let accumulate = stationary",
        "        let pass = (live",
        """        let accumulate = live > 0 && samples > budget.prefix;
        if self.sums.is_none() {
            let bytes = self.w as usize * self.h as usize * 16;
            self.sums = Some([alloc(s.g, bytes)?, alloc(s.g, bytes)?]);
        }
        let gather = if accumulate {
            let (guide,w,h)=smooth.as_ref().ok_or("missing illumination probe")?;
            let previous=self.previous.as_ref().zip(self.previous_guide.as_ref());
            let mut frame=self.params(cam, None);
            frame.left=self.prior_view.unwrap_or(frame.camera);
            frame.size=[self.w,self.h,*w,*h];
            Some(Gather {
                pipeline:&self.gather, sums:self.sums.as_ref().unwrap(), frame,
                depth:&d,previous:previous.map_or(&d,|x|x.0),guide,prior:previous.map_or(guide,|x|x.1),
                reset:previous.is_none()
            })
        } else { None };""",
    )
    s = edit(
        s,
        "self.previous = Some(d.clone());",
        """self.previous = Some(d.clone());
            self.prior_view = Some(cam.into());
            if accumulate { self.sums.as_mut().unwrap().swap(0,1); }""",
    )
    s = edit(s, "sums: &'a [Buffer; 3],", "sums: &'a [Buffer; 2],")
    s = edit(s, "    flags: &'a Buffer,\n    guide:", "    frame: Inputs,\n    guide:")
    j = s.index("pub(super) struct Gather")
    t = s[j:].replace("    size: [u32; 4],\n", "").replace("self.size[", "self.frame.size[")
    t = edit(
        t,
        "NonNull::from(&self.size).cast(), 16, 0",
        "NonNull::from(&self.frame).cast(), std::mem::size_of::<Inputs>(), 0",
    )
    t = replace(
        t,
        "            &acc.acc_n,\n",
        "            self.guide,",
        """            &self.sums[0],
            &self.sums[1],
            self.depth,
            self.previous,""",
    )
    module.write_text(s[:j] + t)
    path = core / "metal_pt.rs"
    s = path.read_text()
    s = replace(
        s,
        "        // Validate current coverage before any historical radiance",
        "        wait_anim_trace(&cbs, &self.pending_as)?;",
        "        // First synchronize and verify the untouched path counts.",
    )
    s = edit(s, "if history_on || repair.as_ref().is_some_and(|x|x.gather.is_some()) {", "if history_on {")
    s = edit(
        s,
        "temporal::completed_paths(&acc_a,w,h,repair.as_ref(),true,total_spp)?;",
        """temporal::completed_paths(&acc_a,w,h,repair.as_ref(),true,total_spp)?;
        if let Some(gather)=repair.as_ref().and_then(|work|work.gather.as_ref()) {
            let commands=[gather.encode(g,acc_ref)?];
            wait_anim_trace(&commands,&self.pending_as)?;
            self.profile_trace(&commands);
        }""",
    )
    path.write_text(s)
