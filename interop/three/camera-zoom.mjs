// GLTFLoader r185 skips KHR_animation_pointer channels. Handle only the
// vertical field of view emitted by NeoBlender, never arbitrary property paths.
export function zoomCameraIndex(target) {
  if (target.path !== 'pointer') return undefined;
  const pointer = target.extensions?.KHR_animation_pointer?.pointer;
  const match = typeof pointer === 'string' && /^\/cameras\/(0|[1-9]\d*)\/perspective\/yfov$/.exec(pointer);
  return match && Number.isSafeInteger(+match[1]) ? +match[1] : undefined;
}

// OrbitControls aims at the origin during construction and assumes an
// unparented camera. Orbit a childless copy in the original camera's local
// space so a transformed parent, a non-centred shot or a roll stays intact.
export function attachCameraControls(OrbitControls, camera, element, center) {
  const orbit = camera.clone(false);
  const ray = orbit.position.clone();
  const offset = center.clone();
  const lastPosition = camera.position.clone(), lastRotation = camera.quaternion.clone();
  // OrbitControls caches its up axis at construction. Express each animated
  // pose in that same coordinate system and rotate edits back to parent space.
  const basis = camera.quaternion.clone().identity();
  const savedBasis = basis.clone(), savedRotation = orbit.quaternion.clone();
  class CameraControls extends OrbitControls {
    saveState() {
      super.saveState();
      savedBasis.copy(basis);
      savedRotation.copy(orbit.quaternion);
    }
    reset() {
      // reset() dispatches change before its first lookAt().
      basis.copy(savedBasis);
      orbit.quaternion.copy(savedRotation);
      super.reset();
    }
  }
  const controls = new CameraControls(orbit, element);

  function align() {
    lastPosition.copy(camera.position);
    lastRotation.copy(camera.quaternion);
    const up = orbit.up.clone().set(0, 1, 0).applyQuaternion(camera.quaternion).normalize();
    const right = orbit.position.clone().set(1, 0, 0).applyQuaternion(camera.quaternion);
    const rolled = Math.abs(orbit.up.dot(right)) > 1e-7 || orbit.up.dot(up) <= 1e-7;
    basis.setFromUnitVectors(orbit.up, rolled ? up : orbit.up);
    const inverse = basis.clone().invert();
    orbit.position.copy(camera.position).applyQuaternion(inverse);
    orbit.quaternion.multiplyQuaternions(inverse, camera.quaternion);
    orbit.updateMatrixWorld();
    ray.set(0, 0, -1).applyQuaternion(camera.quaternion).normalize();
    offset.copy(center);
    camera.parent?.worldToLocal(offset);
    offset.sub(camera.position);
    const depth = offset.dot(ray);
    const distance = depth > 0 ? depth : Math.max(offset.length(), 0.001);
    controls.target.copy(orbit.position).addScaledVector(ray.applyQuaternion(inverse), distance);
  }
  align();
  controls.saveState();
  controls.addEventListener('start', () => {
    // The animation or a resize may have moved the camera since the last drag.
    if (!camera.position.equals(lastPosition) || !camera.quaternion.equals(lastRotation)) align();
    if (camera.isPerspectiveCamera) {
      orbit.fov = camera.fov;
      orbit.aspect = camera.aspect;
    }
    orbit.zoom = camera.zoom;
    orbit.updateProjectionMatrix();
  });
  controls.addEventListener('change', () => {
    camera.position.copy(orbit.position).applyQuaternion(basis);
    camera.quaternion.multiplyQuaternions(basis, orbit.quaternion);
    lastPosition.copy(camera.position);
    lastRotation.copy(camera.quaternion);
    if (camera.zoom !== orbit.zoom) {
      camera.zoom = orbit.zoom;
      camera.updateProjectionMatrix();
    }
  });
  return controls;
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
