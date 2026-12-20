//! Local CPU-only timer test. No GPU access, priority changes, spinning, or timers left running.
use std::thread::sleep;
use std::time::{Duration, Instant};

fn main() {
    let mut n = 0;
    println!("run,mode,calls,us");
    for i in 0..120 {
        for offset in 0..6 {
            let kind = (i + offset) % 6;
            let start = Instant::now();
            let end = start + Duration::from_micros(2970);
            let mut calls = 0;
            while let Some(t) = end.checked_duration_since(Instant::now()) {
                let step = match kind {
                    1 if calls == 0 => t * 2 / 3,
                    2 if calls == 0 => t * 3 / 5,
                    3 if calls < 2 && t.as_micros() > 100 => t * 2 / 3,
                    4 if calls < 3 && t.as_micros() > 80 => t * 3 / 5,
                    5 if calls < 3 => t.min(Duration::from_micros(900)),
                    _ => t,
                };
                sleep(step);
                calls += 1;
            }
            assert!(Instant::now() >= end);
            println!("{i},{kind},{calls},{}", start.elapsed().as_secs_f64() * 1e6);
            n += 1;
        }
    }
    assert_eq!(n, 720);
}
