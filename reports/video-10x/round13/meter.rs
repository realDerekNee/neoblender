// Called only after the existing Metal completion fence. Count n_done,
// not the requested budget. Compact repairs write a subset of a pooled
// buffer, so ignore all untouched entries and check tier IDs for overlap.
pub(super) fn completed_paths(
    acc: &Buffer,
    w: u32,
    h: u32,
    pass: Option<&Repair<'_>>,
    full: bool,
    uniform: u32,
) -> Result<(), String> {
    let size = w as usize * h as usize;
    assert!(acc.length() >= size * 16);
    let values = unsafe { std::slice::from_raw_parts(acc.contents().as_ptr().cast::<[f32; 4]>(), size) };
    let mut hist = [0_u64; 2049];
    let mut checked = 0_u64;
    let mut wrong = 0_u64;
    let mut expected = vec![if full { uniform as u16 } else { 0 }; size];
    if let Some(work) = pass {
        expected.fill(work.plan.prefix as u16);
        let ids = work.indices.contents().as_ptr().cast::<u32>();
        let mut seen = vec![false; size];
        for (tier, count) in work.plan.counts.iter().copied().enumerate() {
            let len = count as usize;
            assert!(len <= size && (tier * size + len) * 4 <= work.indices.length());
            let indices = unsafe { std::slice::from_raw_parts(ids.add(tier * size), len) };
            for &i in indices {
                if i as usize >= size || std::mem::replace(&mut seen[i as usize], true) {
                    return Err("invalid or repeated repair index".into());
                }
                expected[i as usize] = work.plan.limits[tier] as u16;
            }
        }
    }
    for (pixel, want) in values.iter().zip(expected) {
        if !full && want == 0 {
            continue;
        }
        let n = pixel[3];
        if !(0.0..=2048.).contains(&n) || n != (n as u32) as f32 {
            return Err("unreadable path accumulator".into());
        }
        hist[n as usize] += 1;
        checked += 1;
        wrong += u64::from(n != f32::from(want));
    }
    let mut sum = 0;
    let mut bins = String::new();
    for (n, count) in hist.iter().copied().enumerate().filter(|(_, c)| *c > 0) {
        sum += n as u64 * count;
        bins.push_str(&format!(" {n}={count}"));
    }
    let kind = if !full {
        "repairs"
    } else if (w, h) == (1920, 1080) {
        "observed"
    } else {
        "guide"
    };
    eprintln!("gpu_done {kind} {w} {h} {checked} {sum} {wrong}{bins}");
    Ok(())
}
