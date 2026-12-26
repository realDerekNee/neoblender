// tsc --strict --noEmit --module nodenext npm/test/preview-types.ts
import type { Scene } from '../index.js';

declare const scene: Scene;
const preview = scene.createPreview({ denoise: 'guided' });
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
