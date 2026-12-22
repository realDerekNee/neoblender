//! Lookup tables built on first use, possibly in parallel, without holding a `OnceLock` while they are built.
//!
//! `OnceLock::get_or_init(|| rows.into_par_iter()...)` can hang a whole rayon pool. A worker that waits for its
//! parallel build inside `get_or_init` keeps running other rayon jobs meanwhile; if one of them needs the same table,
//! it waits for the initialisation that the same thread is in the middle of, and never returns. The other workers then
//! wait on the same cell and everything that uses the pool stops. Seen in CI: a CPU render's pixel job built
//! `conductor::data()`, picked up another pixel job while `solve` ran in parallel, and that job asked for the table.

use std::sync::OnceLock;

/// The table in `cell`, built by `build` on first use. `build` runs outside the cell: a caller that needs the table
/// while it is being built (another thread, or a job the building thread picked up) builds it too instead of waiting.
/// The first value stored is kept and later ones are dropped, so `build` must be deterministic; every table here is a
/// pure function of constants.
pub(crate) fn get_or_build<T>(cell: &OnceLock<T>, build: impl FnOnce() -> T) -> &T {
    if let Some(value) = cell.get() {
        return value;
    }
    let _ = cell.set(build());
    cell.get().expect("set above or by another builder")
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::cell::Cell;

    thread_local!(static DEPTH: Cell<u32> = const { Cell::new(0) });

    // The building thread itself asks for the table, as a rayon job it steals would. With `get_or_init` this waits
    // forever; here the inner call builds its own copy and both callers get the stored one.
    #[test]
    fn a_builder_that_needs_its_own_table_returns() {
        static TABLE: OnceLock<Vec<u32>> = OnceLock::new();
        fn table() -> &'static [u32] {
            get_or_build(&TABLE, || {
                DEPTH.with(|d| d.set(d.get() + 1));
                if DEPTH.with(|d| d.get()) == 1 {
                    assert_eq!(table().len(), 64);
                }
                (0..64u32).into_par_iter().map(|i| i * i).collect()
            })
        }
        assert_eq!(table()[7], 49);
        assert_eq!(DEPTH.with(|d| d.get()), 2);
    }

    #[test]
    fn concurrent_first_uses_agree() {
        static TABLE: OnceLock<Vec<u64>> = OnceLock::new();
        let seen: Vec<usize> = (0..256)
            .into_par_iter()
            .map(|_| get_or_build(&TABLE, || (0..4096u64).into_par_iter().map(|i| i * 3).collect()).as_ptr() as usize)
            .collect();
        assert!(seen.iter().all(|&p| p == seen[0]));
        assert_eq!(TABLE.get().unwrap()[4095], 12285);
    }
}
