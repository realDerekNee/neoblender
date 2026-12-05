# Vendored denoiser weights

`rt_hdr_alb_nrm_small.tza` — Intel Open Image Denoise trained weights for the RT filter, HDR color +
albedo + normal, `small` network (what OIDN >= 2.2 runs at `quality = fast`). Used by the Metal UNet
denoiser (`src/metal_nn.rs`, `HB_DENOISER=metal-nn`), embedded with `include_bytes!` so no network
access is needed at build or run time.

- Source: https://github.com/RenderKit/oidn-weights at commit `28883d1769d5930e13cf7f1676dd852bd81ed9e7`
  (the `weights` submodule of OIDN v2.5.0, the version Blender 5.3 ships), Git LFS object
  `sha256:980ea307e7825cae23ed8b1addf8de62ece84b61094795a5631ebf1c91b2e1a7` (641480 bytes).
- License: Apache License 2.0 (`LICENSE-oidn-weights.txt`), Copyright Intel Corporation.
- Format: OIDN tensor archive v2 (`core/tza.cpp`): fp16 OIHW conv weights + biases.
