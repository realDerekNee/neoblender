// GLTFLoader r185 skips KHR_animation_pointer channels. Handle only the
// vertical field of view emitted by NeoBlender, never arbitrary property paths.
export function zoomCameraIndex(target) {
  if (target.path !== 'pointer') return undefined;
  const pointer = target.extensions?.KHR_animation_pointer?.pointer;
  const match = typeof pointer === 'string' && /^\/cameras\/(0|[1-9]\d*)\/perspective\/yfov$/.exec(pointer);
  return match && Number.isSafeInteger(+match[1]) ? +match[1] : undefined;
}

// Call once after loading and before creating mixer actions. Call the returned
// function after mixer.update() or mixer.setTime(), including when scrubbing.
export async function bindCameraZoom(THREE, gltf) {
  const {parser, scene, animations} = gltf;
  const {json, associations} = parser;
  if (!json.extensionsUsed?.includes('KHR_animation_pointer')) return () => {};

  // A camera can be shared by multiple nodes, or attached to a group when
  // the same node also owns a mesh. Bind every instance in the active scene.
  const instances = new Map();
  scene.traverse(camera => {
    if (!camera.isPerspectiveCamera) return;
    const node = associations.get(camera)?.nodes ?? associations.get(camera.parent)?.nodes;
    const index = json.nodes?.[node]?.camera;
    if (index === undefined) return;
    if (!instances.has(index)) instances.set(index, []);
    instances.get(index).push(camera);
  });

  const previous = new Map();
  const additions = [];
  for (const [i, animation] of (json.animations ?? []).entries()) {
    const clip = animations[i];
    const bound = new Set(clip.tracks.map(t => t.name));
    for (const {target, sampler} of animation.channels) {
      const cameras = instances.get(zoomCameraIndex(target));
      if (!cameras) continue;
      const {input, output, interpolation = 'LINEAR'} = animation.samplers[sampler];
      if (interpolation !== 'LINEAR' && interpolation !== 'STEP') {
        throw Error('Unsupported camera zoom interpolation: ' + interpolation);
      }
      const [times, fovs] = await Promise.all([input, output].map(id => parser.getDependency('accessor', id)));
      if (times.itemSize !== 1 || fovs.itemSize !== 1 || !times.count || times.count !== fovs.count) {
        throw Error('Expected matching scalar times and camera yfov values');
      }
      const seconds = new Float32Array(times.count);
      const degrees = new Float32Array(times.count);
      for (let k = 0; k < seconds.length; k++) {
        seconds[k] = times.getX(k);
        const fov = fovs.getX(k);
        if (!Number.isFinite(seconds[k]) || seconds[k] < 0 || (k && seconds[k] <= seconds[k - 1]) ||
            !(fov > 0 && fov < Math.PI)) throw Error('Invalid camera zoom key ' + k);
        degrees[k] = THREE.MathUtils.radToDeg(fov);
      }
      for (const camera of cameras) {
        previous.set(camera, undefined);
        const name = camera.uuid + '.fov';
        if (bound.has(name)) continue;
        bound.add(name);
        const mode = interpolation === 'STEP' ? THREE.InterpolateDiscrete : THREE.InterpolateLinear;
        additions.push([clip, new THREE.NumberKeyframeTrack(name, seconds, degrees, mode)]);
      }
    }
  }
  // Validate every sampler before mutating a clip. Zoom may be the only track.
  for (const [clip, track] of additions) {
    clip.tracks.push(track);
    clip.duration = Math.max(clip.duration, track.times[track.times.length - 1]);
  }

  return () => {
    for (const [camera, fov] of previous) {
      if (camera.fov !== fov) {
        camera.updateProjectionMatrix();
        previous.set(camera, camera.fov);
      }
    }
  };
}
