# Contributing to NeoBlender

Thank you for your interest in contributing to NeoBlender!

## Development Prerequisites

- **Rust** 1.85+ (edition 2021) with `rustfmt` and `clippy` components
- **macOS (Apple Silicon)** for Metal GPU ray-tracing and Metal NN denoiser development (Linux/Windows run the multi-threaded CPU path tracer and modeling kernel)
- **Blender 5.2+** *(optional)* for testing `neoblender-bridge` and Cycles parity benchmarks
- **FFmpeg** *(optional)* for MP4/GIF video export tests

## Getting Started

```bash
# Build all workspace crates
cargo build --release

# Run the core test suite (does not require Blender)
cargo test --workspace --exclude neoblender-bridge

# Run with Blender bridge integration tests (requires Blender installed)
cargo test -p neoblender-bridge

# Format and lint
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -A clippy::all -D clippy::correctness -D clippy::suspicious -D warnings

# Build rustdoc with warnings denied
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --workspace
```

## Code Standards

- **Language**: All code, comments, documentation, and commit messages must be in **English**.
- **Determinism**: Modeling operations, BVH queries, and path-traced renders must remain deterministic across runs on the same device.
- **CPU/GPU Parity**: Any shading, sampling, or lighting change in `crates/neoblender-render/src/pathtracer.rs` must be mirrored in `crates/neoblender-render/src/metal_pt.metal` and pass `neoblender_render::tests::gpu_matches_cpu`.
- **Watertightness**: Geometry and modifier changes in `neoblender-kernel` must preserve 2-manifold watertightness (`topology_stats().watertight == true`, `non_manifold_edges == 0`).
- **Benchmarks**: Performance changes should include reproducible before/after numbers on the same hardware (`bench/persistent_bench.py`, `bench/stage_ab.py`, or `bench/quality_compare.py`).

## Pull Request Process

1. Fork the repository and create a focused feature/fix branch.
2. Keep commits small, atomic, and well-described (imperative mood, e.g., `render: add multiscatter GGX glass LUT`).
3. Ensure `cargo fmt --check`, `cargo clippy`, `cargo test`, and `cargo doc` pass locally.
4. Fill out the pull request template with reproduction/verification steps and benchmark deltas where applicable.
