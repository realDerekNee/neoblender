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

Run both uniform pairs with the integrated driver. Each pair now saves
the display of the same linear mean and records hashes for all three PNGs.
The six-window check is additional to the four shared regions. It keeps
the original absolute error requirement and also requires the shared
squared-error test on each of the six windows. Compare both integer sums
before rounding. This also rejects isolated large errors.

Each box must also pass the [shared signed edge test](UNIFORM_CAMERA.md#edge-retention-amended-in-r5)
on that seed. Compare Neo to its paired Cycles projection minus 0.02 or
to 0.90. Either bound suffices. A flat reference requires exact RGB.
The earlier band-pass diagnostic remains useful for inspection.

From this directory, with NumPy and Pillow installed, use the original
pair directories and the frozen manifest.

```sh
python3 window_gate.py scanlands-windows.json "$work"/pair-*-uniform
```

The checker verifies the source and linear reference identities, paired
controls and image checksums. A successful exit requires the local comparisons
and the integrated pair checks on every seed. The structure diagnostic is
separate from this test.
