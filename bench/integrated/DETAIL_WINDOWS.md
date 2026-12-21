# Display detail acceptance

Freeze the window manifest before rendering the candidate. The manifest is
used offline only. The renderer must never load it or the references.

For each seed, keep the final timed frame of each renderer with the project
view transform, look, exposure and gamma. Use the same reference as the
linear score. Average the two independent Cycles 256 frames in linear RGB
before applying that same Blender display transform once, without dither.
Save 8-bit RGB, with the origin at top left. Each manifest row is a label,
x, y, width and height in native pixels. No registration, resizing, contrast
adjustment or masks. At 200% repeat each pixel in a 2 by 2 block.

Compare the sum of absolute 8-bit RGB differences to the reference in
every window, dividing by the channel count for display only. A tie passes.
One failure on either seed fails the local gate even if the overall linear
score passes. Require the original paired quality and time checks too.

A low absolute error can still hide texture loss. In addition, compare the
display luminance band (Gaussian sigma 0.8 minus sigma 2.0 pixels) to the
structure shared by both independently rendered high-sample images. Use
the mean cross product with those images divided by their mutual cross
product. Report amplitude relative to 100%, along with the baseline and
the controls. Inspect full-size and 200% comparisons for blur, false edges,
bright outliers and noise. No additional numerical pass threshold is
implied by that diagnostic.

## Reproduce the gate

Use the same Blender build as the pair. Run the Blender reference step
under the GPU queue. Set `manifest` to the precommitted JSON, `blend` to
the project and `work` to the directory used for both uniform pairs.

```sh
cd bench/integrated
blender -b --factory-startup -Y --python-exit-code 1 -P detail_reference.py -- \
    "$manifest" "$blend" "$work/reference" "$work/mean.png"
python3 window_gate.py "$manifest" "$work/mean.png" "$work"/pair-*-uniform
```

The second command needs NumPy and Pillow. It verifies the source and
linear reference identities, the paired controls and the linear checksums.
Keep the original display PNGs with the pair. The gate records their hashes
and reports `detail` separately from `paired`. A successful exit requires
both on every seed. The structure diagnostic is separate from this test.
