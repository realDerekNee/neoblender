// Compiled only in the isolated A+B runner. Use the same A shutter, neural
// denoiser and final display as the matched A arm. No second path estimator.
#[cfg(target_os = "macos")]
impl AnimSequenceRenderer {
    pub fn hybrid(
        &mut self,
        scene: &Scene,
        frames: &[EvaluatedFrame],
        begin: usize,
        output: &mut dyn std::io::Write,
    ) -> Result<(), String> {
        use crate::metal_pt::paired::{Neighbors, Resolve};
        let mut resolve = Resolve::new(
            self.gpu.as_ref().ok_or("no GPU")?,
            self.width,
            self.height,
            &vec![0; self.inc.obj_ids.len()],
        )?;
        let mut window = std::collections::VecDeque::new();
        let mut radiance = std::collections::VecDeque::new();
        let mut first = 0;
        let last = frames.len() - 1;
        let start = Instant::now();
        for i in 0..frames.len() {
            while first < i.saturating_sub(2) {
                window.pop_front();
                first += 1;
            }
            while first + window.len() <= (i + 2).min(last) {
                let index = first + window.len();
                let f = &frames[index];
                let sub = vec![f.clone(); 64];
                let PendingAnimFrame::Gpu(pending, cam) = self.trace_frame(scene, f, None, &sub, begin + index) else {
                    return Err("unexpected hybrid fallback".into());
                };
                let color = pending.finish()?;
                let worlds: Vec<[[f32; 4]; 3]> = self
                    .inc
                    .obj_ids
                    .iter()
                    .map(|id| {
                        let m = f
                            .object_world
                            .get(id)
                            .copied()
                            .unwrap_or_else(|| scene.objects[id].transform.to_mat4());
                        std::array::from_fn(|row| std::array::from_fn(|c| m.cols[c][row] as f32))
                    })
                    .collect();
                let key = resolve.capture(
                    self.gpu.as_mut().unwrap(),
                    cam,
                    &worlds,
                    &self.inc.obj_inv,
                    &color.hdr_color,
                )?;
                window.push_back(key);
                radiance.push_back((cam, color));
            }
            let at = |j: usize| &window[j.min(last) - first];
            let (cam, mut color) = radiance.pop_front().unwrap();
            let (hdr, count) = resolve.motion(
                self.gpu.as_mut().unwrap(),
                cam,
                Neighbors {
                    left: at(i.saturating_sub(1)),
                    right: at(i + 1),
                    before: at(i.saturating_sub(2)),
                    after: at(i + 2),
                    weights: [i as f32, (last - i) as f32, 0., 0.],
                },
                at(i),
            )?;
            eprintln!("stack_reused {count}");
            color.hdr_color.copy_from_slice(hdr);
            let img = self.postprocess.as_mut().unwrap().finish_gpu(color, cam);
            let now = Instant::now();
            output.write_all(&img.rgba).map_err(|e| e.to_string())?;
            self.stats.write_ms += now.elapsed().as_secs_f64() * 1000.;
            eprintln!("frame {} at {:.3}s", begin + i, start.elapsed().as_secs_f64());
        }
        self.sync_gpu_stats();
        Ok(())
    }
}
