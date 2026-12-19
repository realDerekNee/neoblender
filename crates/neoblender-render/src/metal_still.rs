//! Work bounds and completion fences for Metal stills. No shared driver state is
//! reset here. Other renderers may be using the same device.
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandBufferError as Error, MTLCommandBufferStatus as Status};
use std::cell::Cell;
use std::time::Duration;
#[cfg(not(test))]
use std::time::Instant;

type Command = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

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

    pub fn wait(&self, cb: &Command, stage: &str, index: usize) -> Result<(), String> {
        cb.waitUntilCompleted();
        if cb.status() != Status::Completed {
            let (code, msg) = cb
                .error()
                .map(|e| (e.code(), e.localizedDescription().to_string()))
                .unwrap_or((-1, "unknown command error".into()));
            self.transient.set(recoverable(code, &msg));
            return Err(format!("Metal {stage} command {index} failed ({code}): {msg}"));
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

pub(super) fn run<T>(core: bool, mut render: impl FnMut(&Attempt) -> Result<T, String>) -> Result<T, String> {
    #[cfg(test)]
    if core && SERIAL.get() {
        return render(&Attempt::new(true, true));
    }
    let first = Attempt::new(core, false);
    let original = match render(&first) {
        Err(e) if core && first.transient.get() => e,
        result => return result,
    };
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
    eprintln!("nb: Metal retry 1/1, restarting at sample 0 ({original})");
    std::thread::sleep(Duration::from_millis(50));
    render(&Attempt::new(true, true)).map_err(|e| format!("{original}, Metal retry failed ({e})"))
}

pub(super) struct Passes<'a> {
    attempt: &'a Attempt,
    keep: bool,
    checked: usize,
    total: usize,
    pub commands: Vec<Command>,
}

impl<'a> Passes<'a> {
    pub fn new(attempt: &'a Attempt, keep: bool) -> Self {
        Self {
            attempt,
            keep,
            checked: 0,
            total: 0,
            commands: Vec::new(),
        }
    }

    pub fn submitted(&mut self, cb: Command) -> Result<(), String> {
        self.commands.push(cb);
        let limit = if self.attempt.serial { 1 } else { 3 };
        if self.attempt.core && self.commands.len() - self.checked >= limit {
            self.finish()?;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<(), String> {
        if self.commands.is_empty() && self.total == 0 {
            return Err("no samples".into());
        }
        for cb in &self.commands[self.checked..] {
            self.total += 1;
            self.attempt.wait(cb, "trace", self.total)?;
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
    fn only_transient_failures_replay_once() {
        let hang = "Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)";
        assert!(recoverable(1, hang));
        assert!(recoverable(2, ""));
        for code in [-1, 3, 4, 7, 8, 9, 11, 12] {
            assert!(!recoverable(code, hang));
        }
        for (core, transient, expected) in [(true, true, 2), (false, true, 1), (true, false, 1)] {
            let mut n = 0;
            let result: Result<(), _> = run(core, |a| {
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
