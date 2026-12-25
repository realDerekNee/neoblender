//! Lookup tables built on first use, possibly in parallel, without holding a `OnceLock` while they are built.
//!
//! `OnceLock::get_or_init(|| rows.into_par_iter()...)` can hang a whole rayon pool. A worker that waits for its
//! parallel build inside `get_or_init` keeps running other rayon jobs meanwhile; if one of them needs the same table,
//! it waits for the initialisation that the same thread is in the middle of, and never returns. The other workers then
//! wait on the same cell and everything that uses the pool stops. Seen in CI: a CPU render's pixel job built
//! `conductor::data()`, picked up another pixel job while `solve` ran in parallel, and that job asked for the table.

use crate::cache_dir::{read_table, write_table};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Run Rayon outside the cell. If several workers race, only the winner
/// publishes its result. The builders are deterministic functions of constants.
#[inline]
pub(crate) fn load_or_build<T>(
    cell: &OnceLock<T>,
    load: impl FnOnce() -> Option<T>,
    build: impl FnOnce() -> T,
    save: impl FnOnce(&T),
) -> &T {
    if let Some(value) = cell.get() {
        return value;
    }
    initialize(cell, load, build, save)
}

// The slow path can inline disk I/O and parallel integration, including
// their stack frames. Keep that work out of every bounce after publication.
#[cold]
#[inline(never)]
fn initialize<T>(
    cell: &OnceLock<T>,
    load: impl FnOnce() -> Option<T>,
    build: impl FnOnce() -> T,
    save: impl FnOnce(&T),
) -> &T {
    if let Some(value) = load() {
        let _ = cell.set(value);
    } else if cell.set(build()).is_ok() {
        save(cell.get().expect("just stored"));
    }
    cell.get().expect("set above or by another builder")
}

// These four tables depend on each other. Bump the version for changes
// to the integration, table layout or constants. Platform math libraries
// can differ slightly, so a shared cache keeps targets separate.
pub(crate) fn cache_path(name: &str) -> PathBuf {
    use std::env::consts::{ARCH, OS};
    crate::cache_dir::neoblender_cache_dir().join(format!("ggx_{name}_v3_{OS}_{ARCH}.f32"))
}

pub(crate) fn read_floats(path: &Path, count: usize) -> Option<Vec<f32>> {
    let mut values = vec![0.0f32; count];
    read_table(path, &mut [bytemuck::cast_slice_mut(&mut values)])?;
    #[cfg(target_endian = "big")]
    for v in &mut values {
        *v = f32::from_le_bytes(v.to_ne_bytes());
    }
    values.iter().all(|v| v.is_finite()).then_some(values)
}

pub(crate) fn save_floats(path: &Path, data: &[f32]) {
    #[cfg(target_endian = "little")]
    write_table(path, &[bytemuck::cast_slice(data)]);
    #[cfg(target_endian = "big")]
    {
        let bytes: Vec<_> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_table(path, &[&bytes]);
    }
}

#[inline]
pub(crate) fn cached_floats<'a>(
    cell: &'a OnceLock<Vec<f32>>,
    name: &str,
    count: usize,
    build: impl FnOnce() -> Vec<f32>,
) -> &'a [f32] {
    if let Some(values) = cell.get() {
        return values;
    }
    load_or_build(
        cell,
        || read_floats(&cache_path(name), count),
        build,
        |v| {
            debug_assert_eq!(count, v.len());
            save_floats(&cache_path(name), v);
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;
    use std::cell::Cell;
    use std::fs;

    fn get_or_build<T>(cell: &OnceLock<T>, build: impl FnOnce() -> T) -> &T {
        load_or_build(cell, || None, build, |_| {})
    }

    #[test]
    fn cache_repairs_partial_corrupt_and_nonfinite_files() {
        let dir = std::env::temp_dir().join(format!("nb-table-test-{}", std::process::id()));
        let path = dir.join("table.f32");
        let values = [0.125, 0.5, 1.];
        save_floats(&path, &values);
        let valid = fs::read(&path).unwrap();
        for mut invalid in [valid[..8].to_vec(), valid.clone(), vec![0; 1024]] {
            invalid[0] ^= 1;
            fs::write(&path, invalid).unwrap();
            assert!(read_floats(&path, values.len()).is_none());
        }
        save_floats(&path, &[0., f32::NAN, 1.]);
        let cell = OnceLock::new();
        let get = || {
            load_or_build(
                &cell,
                || read_floats(&path, 3),
                || values.to_vec(),
                |v| save_floats(&path, v),
            )
        };
        assert_eq!(get(), &values);
        assert_eq!(read_floats(&path, 3).unwrap(), values);
        let warm = OnceLock::new();
        load_or_build(
            &warm,
            || read_floats(&path, 3),
            || panic!("cache missed"),
            |_| panic!("rewrote cache"),
        );
        assert_eq!(warm.get().unwrap(), &values);
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }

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
