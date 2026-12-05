---
name: Bug report
about: Report a crash, rendering discrepancy, geometry defect, or incorrect output
title: "[Bug]: "
labels: bug
---

## Summary
A concise description of the bug.

## Minimal Reproduction
Include a minimal `.nb` script or command that reproduces the issue:

```python
units("m")
# minimal scene here
```

Command run:
```bash
neoblender eval repro.nb --pathtrace out.png -W 640 -H 480 -s 12
```

## Expected Behavior
What should have happened (include Cycles comparison or topology stats if relevant).

## Actual Behavior
Error message, wrong geometry (`wt=...`), visual artifact, or panic backtrace.

## Environment
- OS & CPU/GPU (e.g., macOS 15, Apple M4 Max):
- Rust version (`rustc --version`):
- Commit hash (`git rev-parse --short HEAD`):
- Device (`metal` / `cpu` / `wasm`):
- Blender version (if applicable):
