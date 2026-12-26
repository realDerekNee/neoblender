import {Extension} from '@gltf-transform/core';
import {zoomCameraIndex} from './camera-zoom.mjs';

// sourceCamera describes only the active (first) view. Preserve every other
// lens and leave animated projections at their first key.
export function restoreCaptureFov(root, zoom, degrees) {
  if (!Number.isFinite(degrees) || degrees <= 0 || degrees >= 180) return;
  const [active] = root.listCameras();
  if (active?.getType() !== 'perspective') return;
  if (zoom) for (const camera of zoom.targets.values()) if (camera === active) return;
  active.setYFov(degrees * Math.PI / 180);
}

// glTF Transform 4.5.1 retains the sampler but drops unknown target extensions.
// Associate channels with camera objects so writer indices can change safely.
export class CameraPointers extends Extension {
  static EXTENSION_NAME = 'KHR_animation_pointer';
  extensionName = CameraPointers.EXTENSION_NAME;
  targets = new Map();

  read(context) {
    for (const [i, animation] of context.animations.entries()) {
      const def = context.jsonDoc.json.animations[i];
      for (const [j, channel] of animation.listChannels().entries()) {
        if (channel.getTargetPath() !== 'pointer') continue;
        const target = def.channels[j].target;
        const camera = context.cameras[zoomCameraIndex(target)];
        if (target.node !== undefined || camera?.getType() !== 'perspective') {
          throw Error('Expected a perspective camera yfov pointer at animation ' + i + ', channel ' + j);
        }
        this.targets.set(channel, camera);
      }
    }
    return this;
  }

  write(context) {
    let written = 0;
    for (const [animation, i] of context.animationIndexMap) {
      const def = context.jsonDoc.json.animations[i];
      for (const [j, channel] of animation.listChannels().entries()) {
        if (channel.getTargetPath() !== 'pointer') continue;
        const camera = context.cameraIndexMap.get(this.targets.get(channel));
        if (camera === undefined) throw Error('Camera zoom target lost during compression');
        const target = def.channels[j].target;
        (target.extensions ??= {})[this.extensionName] = {pointer: '/cameras/' + camera + '/perspective/yfov'};
        written++;
      }
    }
    if (written !== this.targets.size) throw Error('Camera zoom channel lost during compression');
    return this;
  }
}
