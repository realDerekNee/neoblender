//! Opt-in work counters, kept out of timed and distribution builds.
//! Each ray reduces locally (including early exits) before touching TLS.
//! Drain from the same Rayon pool after the measured render has joined.
use std::cell::RefCell;

#[derive(Clone, Copy, Default, serde::Serialize)]
struct Counts {
    rays: u64,
    nodes: u64,
    mask_popcount: [u64; 5],
    leaf_visits: u64,
    triangle_tests: u64,
    triangle_hits: u64,
    // A closer leaf in this node has already lowered the ray limit.
    beyond_limit: u64,
    skipped_nodes: u64,
}

impl Counts {
    fn add(&mut self, other: Self) {
        self.rays += other.rays;
        self.nodes += other.nodes;
        for (a, b) in self.mask_popcount.iter_mut().zip(other.mask_popcount) {
            *a += b;
        }
        self.leaf_visits += other.leaf_visits;
        self.triangle_tests += other.triangle_tests;
        self.triangle_hits += other.triangle_hits;
        self.beyond_limit += other.beyond_limit;
        self.skipped_nodes += other.skipped_nodes;
    }
}

thread_local! {
    static WORK: RefCell<[Counts; 2]> = RefCell::new(Default::default());
}

pub(super) struct Ray {
    kind: usize,
    counts: Counts,
}

impl Ray {
    pub(super) fn new(shadow: bool) -> Self {
        Self {
            kind: shadow as usize,
            counts: Counts {
                rays: 1,
                ..Default::default()
            },
        }
    }

    pub(super) fn node(&mut self, mask: u32) {
        self.counts.nodes += 1;
        self.counts.mask_popcount[mask.count_ones() as usize] += 1;
    }

    pub(super) fn leaf(&mut self) {
        self.counts.leaf_visits += 1;
    }

    pub(super) fn test(&mut self, beyond_limit: bool) {
        self.counts.triangle_tests += 1;
        self.counts.beyond_limit += beyond_limit as u64;
    }

    pub(super) fn hit(&mut self) {
        self.counts.triangle_hits += 1;
    }

    pub(super) fn skip(&mut self) {
        self.counts.skipped_nodes += 1;
    }
}

impl Drop for Ray {
    fn drop(&mut self) {
        WORK.with(|v| v.borrow_mut()[self.kind].add(self.counts));
    }
}

/// Drain per-thread BVH4 work counts. Use only after joining all render
/// tasks in an isolated process with one Rayon pool. Never time this build.
pub fn take_bvh4_counts() -> serde_json::Value {
    let take = || WORK.with(|v| v.take());
    let mut sums = take();
    for pair in rayon::broadcast(|_| take()) {
        for (all, one) in sums.iter_mut().zip(pair) {
            all.add(one);
        }
    }
    serde_json::json!({"closest":sums[0],"shadow":sums[1]})
}
