## Summary
- Briefly describe the motivation and changes in this pull request.

## Verification
- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -A clippy::all -D clippy::correctness -D clippy::suspicious -D warnings`
- [ ] `cargo test --workspace --exclude neoblender-bridge`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace`
- [ ] CPU/GPU parity (`gpu_matches_cpu`) verified (if rendering changed)
- [ ] Watertightness verified (if modeling/CSG/bevel changed)

## Benchmarks / Visual Comparisons (if applicable)
Include hardware details, exact commands run, and before/after metrics or comparison images.
