// tsc --strict --noEmit --module nodenext npm/test/preview-types.ts
import type { PreviewCamera, Scene } from '../index.js';

declare const scene: Scene;
const preview = scene.createPreview({ denoise: 'guided' });
const current: number = preview.frame;
const seekable: boolean = preview.canSetFrame;
const restarted: boolean = seekable && preview.setFrame(current + 0.5);
if (restarted) preview.advance();
// @ts-expect-error Select a time with setFrame.
preview.frame = 5;
// @ts-expect-error A frame must be a number.
preview.setFrame('5');
// @ts-expect-error A time is required even when restoring authored focus.
preview.setFrame();
const resized: boolean = preview.resize(320, 192);
if (resized) preview.advance();
// @ts-expect-error Both dimensions are required.
preview.resize(320);
const original: PreviewCamera = preview.camera;
const changed: boolean = preview.setCamera({ position: [0, -3, 1], target: Float64Array.of(0, 0, 0.2), lens: 42 });
if (changed) preview.setCamera(original);
preview.setCamera(null);
// @ts-expect-error Framing edits cannot advance the animation.
preview.setCamera({ frame: 2 });
// @ts-expect-error Camera directions use triples.
preview.setCamera({ up: [0, 1] });
const optics: { distance: number; fstop: number } | null = preview.focus;
preview.setFocus(optics);
// @ts-expect-error Change the aperture through setFocus.
preview.focus = null;
const center: number | undefined = preview.focusDistanceAt(0.5, 0.5);
// @ts-expect-error Both normalized coordinates are required.
preview.focusDistanceAt(0.5);
const distance = preview.focusDistance(12, 5);
const reset: boolean = distance === undefined
  ? preview.setFocus(null)
  : preview.setFocus({ distance, fstop: 1.4 });
if (reset) preview.advance();

// @ts-expect-error A sky pick has no distance.
preview.setFocus({ distance, fstop: 1.4 });
// @ts-expect-error Both numbers are required for a thin lens.
preview.setFocus({ distance: 2 });
// @ts-expect-error Pinhole mode requires explicit null.
preview.setFocus();
preview.free();
