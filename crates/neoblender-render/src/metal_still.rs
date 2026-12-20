//! Work bounds and completion fences for Metal stills. No shared driver state is
//! reset here. Other renderers may be using the same device.
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferError as Error, MTLCommandBufferStatus as Status};
use std::cell::Cell;
use std::time::{Duration, Instant};

type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

// The ordinary criterion disables itself if its first check would be
// beyond the sampling cap (e.g. 80 spp at 0.01). An explicitly requested
// pilot has its own, earlier check. Only revive sampling when explicitly
// enabled; never turn a raw reference or fallback into an adaptive render.
pub(super) fn short_pilot(spp: u32, ui: Option<&str>) -> Option<crate::adaptive::Adaptive> {
    if !(64..1024).contains(&spp) {
        return None;
    }
    let threshold = match ui?.trim() {
        "auto" => 0.,
        value => {
            let n = value.parse::<f32>().ok()?;
            if !n.is_finite() || n <= 0. {
                return None;
            }
            n
        }
    };
    crate::adaptive::Adaptive::new(spp, threshold, 4)
}

pub(super) struct Attempt {
    pub core: bool,
    serial: bool,
    transient: Cell<bool>,
}

fn recoverable(code: isize, message: &str) -> bool {
    let code = Error(code as usize);
    code == Error::Timeout
        || (code == Error::Internal
            && [
                "kIOGPUCommandBufferCallbackErrorHang",
                "kIOGPUCommandBufferCallbackErrorInnocentVictim",
                "kIOGPUCommandBufferCallbackErrorImpactingInteractivity",
            ]
            .iter()
            .any(|s| message.contains(s)))
}

#[cfg(test)]
thread_local! {
    // Test-only. Never stall a GPU or put invalid commands on its queue.
    static FAILURES: Cell<u32> = const { Cell::new(0) };
    pub(crate) static TEST_PREFIX: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static TEST_DENSE: Cell<bool> = const { Cell::new(false) };
    pub(crate) static TEST_PACKED: Cell<bool> = const { Cell::new(false) };
    pub(crate) static TEST_BUDGET: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static UNINTERRUPTED: Cell<bool> = const { Cell::new(false) };
    pub(crate) static FAIL_AT: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static REPLAY_FROM: Cell<Option<u32>> = const { Cell::new(None) };
    pub(crate) static SERIAL: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn fail_next_traces(count: u32) {
    FAILURES.set(count);
}

impl Attempt {
    fn new(core: bool, serial: bool) -> Self {
        Self {
            core,
            serial,
            transient: Cell::new(false),
        }
    }

    pub fn recovering(&self) -> bool {
        self.serial
    }

    // One sample per pixel is the indivisible unit, including for very large
    // films. Keep the full film's grouping for crop renders.
    pub fn paths(&self, legacy: usize) -> usize {
        if self.serial {
            524_288
        } else if self.core {
            legacy.min(2_097_152)
        } else {
            legacy
        }
    }

    pub fn batch(&self, capacity: usize, pixels: usize, spp: u32) -> u32 {
        let limit = if self.serial {
            8
        } else if self.core {
            64
        } else {
            spp
        };
        ((capacity / pixels.max(1)) as u32).clamp(1, spp.min(limit))
    }

    // The opaque wavefront pool needs 204 bytes per live path. Use
    // at most 1/32 of Metal's recommended working set for automatic
    // selection. Explicit wavefront mode retains its previous floor.
    fn wavefront_budget(working_set: usize) -> usize {
        working_set / 32 / 204
    }

    pub fn wavefront_capacity(&self, working_set: usize) -> usize {
        self.paths(Self::wavefront_budget(working_set).clamp(1_310_720, 3_700_000))
    }

    // The reported long opaque stalls were inside the fused shader.
    // Keep hardware intersection, shading and shadow traversal in separate
    // dispatches on eligible references. Never force a new large allocation
    // on a large film or a low-memory device. Do not switch on a retry:
    // one reference must keep a single integrator across checkpoints.
    pub fn split_reference(&self, fixed: bool, film_pixels: usize, working_set: usize) -> bool {
        let budget = Self::wavefront_budget(working_set);
        self.core && fixed && budget >= 1_310_720 && (1..=budget.min(2_097_152)).contains(&film_pixels)
    }

    // Keep sample reduction and the 8x8 threadgroup shape unchanged. A
    // dispatch covers contiguous complete rows, including for window renders.
    pub fn band_rows(&self, width: u32, height: u32, samples: u32, budget: u32) -> u32 {
        #[cfg(test)]
        let budget = TEST_BUDGET.get().unwrap_or(budget);
        if !self.core || budget == 0 {
            return height;
        }
        let limit = if self.serial { budget.min(131_072) } else { budget };
        let rows = limit / width.max(1) / samples.max(1);
        height.min((rows / 8 * 8).max(8))
    }

    // Only combine complete film groups. A final partial group is handled
    // by the caller at the original convergence boundary.
    pub fn packed_batch(&self, capacity: usize, live: usize, spp: u32, group: u32) -> u32 {
        self.batch(capacity, live, spp) / group * group
    }

    pub fn wait(&self, cb: &Command, stage: &str, index: usize) -> Result<(), String> {
        cb.waitUntilCompleted();
        self.check_result(cb, stage, index)
    }

    fn check_result(&self, cb: &Command, stage: &str, index: usize) -> Result<(), String> {
        if cb.status() != Status::Completed {
            // Failed submissions need not have all four timestamps. A
            // zero means unavailable. Do not infer GPU time from CPU wait.
            if self.core {
                eprintln!(
                    "nb: Metal failure {stage} command {index}, host seconds kernel [{:.6},{:.6}] gpu [{:.6},{:.6}]",
                    cb.kernelStartTime(),
                    cb.kernelEndTime(),
                    cb.GPUStartTime(),
                    cb.GPUEndTime()
                );
            }
            let error = cb.error();
            if let Some(e) = &error {
                // Only print Metal's encoder report, never arbitrary userInfo.
                // SAFETY: this framework constant is a process-lifetime NSString.
                let key = unsafe { objc2_metal::MTLCommandBufferEncoderInfoErrorKey };
                if let Some(info) = e.userInfo().objectForKey(key) {
                    // SAFETY: Metal documents this entry as an NSArray. Its
                    // NSObject description has NSString return type.
                    let detail: Retained<objc2_foundation::NSString> = unsafe { objc2::msg_send![&*info, description] };
                    eprintln!("nb: Metal encoder status: {detail}");
                }
            }
            let (code, msg) = error
                .map(|e| (e.code(), e.localizedDescription().to_string()))
                .unwrap_or((-1, "unknown command error".into()));
            self.transient.set(recoverable(code, &msg));
            let location = cb.label().map_or(String::new(), |s| format!(" [{s}]"));
            return Err(format!(
                "Metal {stage} command {index} failed ({code}){location}: {msg}"
            ));
        }
        #[cfg(test)]
        if stage == "trace" && FAILURES.get() > 0 {
            FAILURES.set(FAILURES.get() - 1);
            self.transient.set(true);
            return Err(format!("injected test failure after {stage} command {index}"));
        }
        Ok(())
    }
}

pub(super) fn run<T>(
    core: bool,
    start: u32,
    mut render: impl FnMut(&Attempt) -> Result<T, String>,
) -> Result<T, String> {
    // The first-frame runner shares a display GPU. Use the bounded,
    // single-in-flight schedule on the *first* attempt and never retry it.
    if neoblender_ir::envvar::var("CORE_PACED").as_deref() == Ok("1") {
        return render(&Attempt::new(core, true));
    }
    #[cfg(test)]
    if core && SERIAL.get() {
        return render(&Attempt::new(true, true));
    }
    #[cfg(test)]
    if core && FAIL_AT.get() == Some(start) {
        FAIL_AT.set(None);
        fail_next_traces(1);
    }
    let first = Attempt::new(core, false);
    let original = match render(&first) {
        Err(e) if core && first.transient.get() => e,
        result => return result,
    };
    if neoblender_ir::envvar::var("BENCH_STOP_ON_RESET").as_deref() == Ok("1") {
        return Err(original);
    }
    #[cfg(test)]
    REPLAY_FROM.set(Some(start));
    // Rate-limit recovery across simultaneous clients. The first render
    // has already drained all commands and relinquished every lock.
    #[cfg(not(test))]
    {
        static LAST: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| t.elapsed() < Duration::from_secs(5)) {
            return Err(format!("{original}, Metal retry cooling down"));
        }
        *last = Some(Instant::now());
    }
    eprintln!("nb: Metal retry 1/1, restarting at sample {start} ({original})");
    std::thread::sleep(Duration::from_millis(50));
    render(&Attempt::new(true, true)).map_err(|e| format!("{original}, Metal retry failed ({e})"))
}

// Limit continuous GPU occupancy on a shared display device. A short
// individual command need not leave any idle interval between commands.
// Only pause after the entire local queue has been drained. During recovery
// keep the reduced queue depth for all remaining reference checkpoints.
#[derive(Clone, Copy)]
struct Pacing {
    inflight: usize,
    burst: Duration,
    gap: Duration,
}

// A small film can afford the extra sample required by legacy light
// selection without increasing the work per dispatch or queue depth.
// Keep the original ceiling on larger films and on long reference runs.
pub(super) fn short_still(pixels: usize, spp: u32) -> bool {
    (pixels <= 640 * 360 && spp <= 12) || (pixels <= 360 * 360 && spp == 13)
}

impl Pacing {
    fn preview(pixels: usize, spp: u32) -> Option<Self> {
        // Keep the GPU queue strictly serial. Short bounded previews
        // yield once per 10 ms of work, instead of sleeping for 3 ms
        // after almost every sample. Long renders keep their old policy.
        short_still(pixels, spp).then_some(Self {
            inflight: 1,
            burst: Duration::from_millis(10),
            gap: Duration::from_millis(1),
        })
    }

    fn new(reference: bool, recovering: bool) -> Option<Self> {
        let (inflight, burst, gap) = match (reference, recovering) {
            (_, true) => (1, 5, 3),
            (true, false) => (2, 12, 2),
            _ => return None,
        };
        Some(Self {
            inflight,
            burst: Duration::from_millis(burst),
            gap: Duration::from_millis(gap),
        })
    }

    fn pause(self, elapsed: Duration) -> Option<Duration> {
        (elapsed >= self.burst).then_some(self.gap)
    }
}

pub(super) struct Passes<'a> {
    attempt: &'a Attempt,
    keep: bool,
    pacing: Option<Pacing>,
    limit: usize,
    last_yield: Instant,
    pub yields: usize,
    pub paused: Duration,
    // Sleeps before the latest submitted command, excluding any last
    // post-completion pause that falls outside the GPU timestamp span.
    pub paused_before_last: Duration,
    checked: usize,
    total: usize,
    pub commands: Vec<Command>,
}

impl<'a> Passes<'a> {
    pub fn new(attempt: &'a Attempt, keep: bool, reference: bool, recovering: bool) -> Self {
        let pacing = Pacing::new(reference, recovering || attempt.serial);
        Self {
            attempt,
            keep,
            pacing,
            limit: pacing.map_or(3, |p| p.inflight),
            last_yield: Instant::now(),
            yields: 0,
            paused: Duration::ZERO,
            paused_before_last: Duration::ZERO,
            checked: 0,
            total: 0,
            commands: Vec::new(),
        }
    }

    // Keep at most one outstanding trace in a diagnostic run. Metal may
    // label the first reported encoder Affected even when a different
    // command is responsible. Remove that ambiguity within this render.
    pub fn isolate(&mut self) {
        self.limit = 1;
    }

    pub fn short_preview(&mut self, pixels: usize, spp: u32) {
        if self.attempt.serial && self.limit == 1 {
            if let Some(pacing) = Pacing::preview(pixels, spp) {
                self.pacing = Some(pacing);
            }
        }
    }

    pub fn submitted(&mut self, cb: Command) -> Result<(), String> {
        self.paused_before_last = self.paused;
        self.commands.push(cb);
        if self.attempt.core && self.commands.len() - self.checked >= self.limit {
            self.drain_paced()?;
        }
        Ok(())
    }

    /// The CPU may encode a new band while the GPU is busy. It may not
    /// submit it before the preceding band is checked and pacing is paid.
    pub fn commit_serial(&mut self, cb: Command) -> Result<(), String> {
        assert!(self.attempt.serial && self.limit == 1);
        if self.commands.len() != self.checked {
            self.drain_paced()?;
        }
        cb.commit();
        self.paused_before_last = self.paused;
        self.commands.push(cb);
        Ok(())
    }

    pub fn drain_paced(&mut self) -> Result<(), String> {
        self.finish()?;
        if let Some(gap) = self.pacing.and_then(|p| p.pause(self.last_yield.elapsed())) {
            let start = Instant::now();
            std::thread::sleep(gap);
            self.last_yield = Instant::now();
            self.paused += self.last_yield.duration_since(start);
            self.yields += 1;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<(), String> {
        if self.commands.is_empty() && self.total == 0 {
            return Err("no samples".into());
        }
        // The first failure can be a victim. Report every failed
        // command before releasing the leases. A permanent second
        // failure must not be masked by a transient first one.
        let mut errors = Vec::new();
        let mut transient = true;
        for cb in &self.commands[self.checked..] {
            self.total += 1;
            cb.waitUntilCompleted();
            // Keep injected failures scoped to one per attempt.
            #[cfg(test)]
            if !errors.is_empty() && cb.status() == Status::Completed {
                continue;
            }
            if let Err(message) = self.attempt.check_result(cb, "trace", self.total) {
                transient &= self.attempt.transient.get();
                errors.push(message);
            }
        }
        if !errors.is_empty() {
            self.checked = self.commands.len();
            self.attempt.transient.set(transient);
            return Err(errors.join(" | "));
        }
        if !self.keep {
            self.commands.clear();
        }
        self.checked = self.commands.len();
        Ok(())
    }
}

impl Drop for Passes<'_> {
    fn drop(&mut self) {
        // Also runs on early returns inside encoding, before the leases on
        // the mutable accumulators are released.
        for cb in &self.commands[self.checked..] {
            cb.waitUntilCompleted();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_pilot_respects_fixed_samples_and_only_restores_explicit_requests() {
        use crate::adaptive::Adaptive;
        for n in [64, 80] {
            assert!(Adaptive::new(n, 0.01, 0).is_none());
            for flag in [
                None,
                Some("0"),
                Some("off"),
                Some("false"),
                Some("NaN"),
                Some("-1"),
                Some("bad"),
            ] {
                assert!(short_pilot(n, flag).is_none());
            }
            assert_eq!(short_pilot(n, Some("0.01")), Adaptive::new(n, 0.01, 4));
            assert!(short_pilot(n, Some("auto")).is_some());
        }
        assert!(short_pilot(63, Some("0.01")).is_none());
        assert!(short_pilot(1024, Some("0.01")).is_none());
    }

    #[test]
    fn split_only_with_room_for_the_whole_wavefront_pass() {
        let room = 16usize << 30;
        for serial in [false, true] {
            let a = Attempt::new(true, serial);
            let frame = 1280 * 720;
            assert!(a.split_reference(true, frame, room));
            assert!(a.split_reference(true, 1920 * 1080, room));
            assert!(!a.split_reference(false, frame, room));
            assert!(!a.split_reference(true, frame, 4usize << 30));
            assert!(!a.split_reference(true, 3840 * 2160, room * 4));
            assert!(!a.split_reference(true, 0, room));
            assert!(!a.split_reference(true, usize::MAX, room));
            assert!(!Attempt::new(false, serial).split_reference(true, frame, room));
        }
    }

    #[test]
    fn reference_backoff_needs_an_idle_interval() {
        let short = Pacing::preview(320 * 180, 12).unwrap();
        assert_eq!(short.inflight, 1);
        assert_eq!(short.pause(Duration::from_millis(9)), None);
        assert_eq!(short.pause(Duration::from_millis(10)), Some(Duration::from_millis(1)));
        let small = Pacing::preview(360 * 360, 13).unwrap();
        assert_eq!(small.inflight, 1);
        assert_eq!(small.pause(Duration::from_millis(10)), Some(Duration::from_millis(1)));
        assert!(Pacing::preview(360 * 360 + 1, 13).is_none());
        assert!(Pacing::preview(360 * 360, 14).is_none());
        assert!(Pacing::preview(640 * 360, 13).is_none());
        assert!(Pacing::preview(641 * 360, 8).is_none());
        assert!(Pacing::new(false, false).is_none());
        let normal = Pacing::new(true, false).unwrap();
        let retry = Pacing::new(true, true).unwrap();
        assert_eq!(normal.inflight, 2);
        assert_eq!(retry.inflight, 1);
        assert!(retry.gap > normal.gap && retry.burst < normal.burst);
        assert_eq!(normal.pause(Duration::from_millis(11)), None);
        assert_eq!(normal.pause(Duration::from_millis(12)), Some(Duration::from_millis(2)));
        assert_eq!(retry.pause(Duration::from_millis(5)), Some(Duration::from_millis(3)));
    }

    #[test]
    fn bands_cover_the_film_without_crossing_a_row() {
        for (width, height) in [(1, 1), (321, 181), (1280, 720), (3840, 2160), (8192, 113)] {
            for n in [1, 2, 8, 32, 64] {
                for serial in [false, true] {
                    let a = Attempt::new(true, serial);
                    let limit = if serial { 131_072 } else { 393_216 };
                    let rows = a.band_rows(width, height, n, 393_216);
                    assert!(rows > 0 && rows <= height);
                    assert!(rows == height || rows % 8 == 0);
                    let mut visited = vec![0; height as usize];
                    for first in (0..height).step_by(rows as usize) {
                        let end = (first + rows).min(height);
                        assert!((end - first) * width * n <= limit.max(8 * width * n));
                        for x in &mut visited[first as usize..end as usize] {
                            *x += 1;
                        }
                    }
                    assert!(visited.iter().all(|x| *x == 1));
                    assert_eq!(a.band_rows(width, height, n, 0), height);
                    assert_eq!(Attempt::new(false, false).band_rows(width, height, n, 393_216), height);
                }
            }
        }
    }

    #[test]
    fn only_transient_failures_replay_once() {
        let hang = "Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)";
        assert!(recoverable(1, hang));
        assert!(recoverable(2, ""));
        for code in [-1, 3, 4, 7, 8, 9, 11, 12] {
            assert!(!recoverable(code, hang));
        }
        for (core, transient, expected) in [(true, true, 2), (false, true, 1), (true, false, 1)] {
            let mut n = 0;
            let result: Result<(), _> = run(core, 0, |a| {
                assert_eq!(a.serial, n == 1);
                n += 1;
                a.transient.set(transient);
                Err("failed".into())
            });
            assert!(result.is_err());
            assert_eq!(n, expected);
        }
    }

    #[test]
    fn packing_preserves_sample_groups_and_checkpoints() {
        for serial in [false, true] {
            let a = Attempt::new(true, serial);
            let cap = a.paths(3_700_000);
            for spp in [81, 128, 191, 256, 1024] {
                let adaptive = crate::adaptive::Adaptive::new(spp, 0.01, 16).unwrap();
                for film in [317 * 179, 640 * 360, 960 * 540, 1920 * 1080, 3840 * 2160] {
                    let group = a.batch(cap, film, spp);
                    for npx in [film, film / 3, 1] {
                        let capacity = npx * (a.batch(cap, npx, spp) / group * group) as usize;
                        for live in [1, npx.div_ceil(7), npx] {
                            let packed = a.packed_batch(capacity, live, spp, group);
                            assert!(packed > 0 && packed as usize * live <= capacity);
                            let groups = |batch: u32| {
                                let mut samples = Vec::new();
                                let mut i = 0;
                                while i < spp {
                                    let end = (i + batch).min(adaptive.next_stop(i, spp));
                                    while i < end {
                                        let next = end.min(i + group);
                                        samples.push((i, next));
                                        i = next;
                                    }
                                }
                                samples
                            };
                            assert_eq!(groups(group), groups(packed));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn still_dispatch_budget_is_bounded() {
        for serial in [true, false] {
            let a = Attempt::new(true, serial);
            let paths = a.paths(8_000_000);
            for pixels in [1, 96 * 54, 640 * 360, 960 * 540, 1920 * 1080, 3840 * 2160] {
                for spp in [1, 4, 16, 64, 1024, 8192] {
                    let b = a.batch(paths, pixels, spp);
                    assert!((1..=spp).contains(&b));
                    assert!(b as usize * pixels <= paths.max(pixels));
                    assert!(b <= if serial { 8 } else { 64 });
                }
            }
        }
    }
}
