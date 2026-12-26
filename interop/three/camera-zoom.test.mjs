import assert from 'node:assert/strict';
import {NodeIO} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {meshopt} from '@gltf-transform/functions';
import {MeshoptEncoder} from 'meshoptimizer';
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
import {CameraPointers, restoreCaptureFov} from './camera-pointer.mjs';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {attachCameraControls, bindCameraZoom, zoomCameraIndex} from './camera-zoom.mjs';

await Promise.all([MeshoptEncoder.ready, MeshoptDecoder.ready]);
const io = new NodeIO()
  .registerExtensions([...ALL_EXTENSIONS, CameraPointers])
  .registerDependencies({'meshopt.encoder': MeshoptEncoder});

function fixture(interpolation = 'LINEAR', values = [0, 1, 0.8, 0.4]) {
  const bytes = new Uint8Array(new Float32Array(values).buffer);
  const target = {path: 'pointer', extensions: {
    KHR_animation_pointer: {pointer: '/cameras/1/perspective/yfov'}
  }};
  return {
    json: {
      asset: {version: '2.0'}, extensionsUsed: ['KHR_animation_pointer'],
      buffers: [{byteLength: bytes.length, uri: 'keys.bin'}],
      bufferViews: [0, 8].map(byteOffset => ({buffer: 0, byteLength: 8, byteOffset})),
      accessors: [0, 1].map(bufferView => ({
        bufferView, componentType: 5126, count: 2, type: 'SCALAR',
        ...(bufferView ? {} : {min: [0], max: [1]})
      })),
      cameras: [1, 0.8, 0.9].map(yfov => ({type: 'perspective', perspective: {yfov, znear: 0.1}})),
      nodes: [{camera: 1}, {camera: 1}, {camera: 2}], scene: 0, scenes: [{nodes: [0, 1, 2]}],
      animations: [{
        channels: [{sampler: 0, target}],
        samplers: [{input: 0, output: 1, interpolation}]
      }]
    },
    resources: {'keys.bin': bytes}
  };
}

{
  const root = (await io.readJSON(fixture())).getRoot();
  const zoom = root.listExtensionsUsed().find(ext => ext instanceof CameraPointers);
  const lenses = () => root.listCameras().map(camera => camera.getYFov());
  for (const fov of [null, '60', 0, 180, Infinity]) restoreCaptureFov(root, zoom, fov);
  assert.deepEqual(lenses(), [1, 0.8, 0.9]);
  restoreCaptureFov(root, zoom, 90);
  assert.deepEqual(lenses(), [Math.PI / 2, 0.8, 0.9]);
  root.listCameras()[0].dispose();
  restoreCaptureFov(root, zoom, 45); // active camera now has a zoom track
  assert.deepEqual(lenses(), [0.8, 0.9]);
}

async function roundTrip(src) {
  const doc = await io.readJSON(src);
  doc.getRoot().listCameras()[0].dispose(); // force the animated camera to change index
  await doc.transform(meshopt({encoder: MeshoptEncoder, level: 'high'}));
  const packed = await io.writeBinary(doc);
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const gltf = await loader.parseAsync(packed.buffer.slice(packed.byteOffset, packed.byteOffset + packed.length), '');
  const json = gltf.parser.json;
  assert.ok(json.extensionsUsed.includes('KHR_animation_pointer'));
  const target = json.animations[0].channels[0].target;
  assert.equal(zoomCameraIndex(target), 0);
  assert.equal(target.node, undefined);
  return gltf;
}

for (const interpolation of ['LINEAR', 'STEP']) {
  const gltf = await roundTrip(fixture(interpolation));
  const refresh = await bindCameraZoom(THREE, gltf);
  const clip = gltf.animations[0];
  await bindCameraZoom(THREE, gltf);
  assert.equal(clip.tracks.length, 2);
  assert.equal(clip.duration, 1);
  const mixer = new THREE.AnimationMixer(gltf.scene);
  const action = mixer.clipAction(clip).setLoop(THREE.LoopOnce);
  action.clampWhenFinished = true;
  action.play();
  for (const time of [0, 0.75, 0.25, 1]) {
    mixer.setTime(time);
    refresh();
    const fov = 0.8 - 0.4 * (interpolation === 'STEP' ? Math.floor(time) : time);
    for (const [i, camera] of gltf.scene.children.entries()) {
      const expected = i === 2 ? 0.9 : fov;
      assert.ok(Math.abs(camera.fov - THREE.MathUtils.radToDeg(expected)) < 1e-4);
      assert.ok(Math.abs(camera.projectionMatrix.elements[5] - 1 / Math.tan(expected / 2)) < 1e-4);
    }
  }
  action.stop();
  refresh();
  assert.ok(Math.abs(gltf.scene.children[0].projectionMatrix.elements[5] - 1 / Math.tan(0.4)) < 1e-4);
}

// An off-centre shot must not jump to the origin when orbit controls
// initialize, when applying the first dolly, or when resetting the controls.
for (const Camera of [THREE.PerspectiveCamera, THREE.OrthographicCamera]) {
  const camera = new Camera();
  const parent = new THREE.Group();
  parent.position.set(1, 0.5, -2);
  parent.rotation.set(0, 0.5, 0.3);
  parent.scale.setScalar(1.5);
  parent.add(camera);
  camera.position.set(1.3, 2, 3);
  camera.lookAt(0, 1.2, -1);
  camera.rotateZ(0.31);
  const eye = camera.position.clone(), rotation = camera.quaternion.clone();
  const center = new THREE.Vector3(0.5, -0.3, 0);
  const controls = attachCameraControls(OrbitControls, camera, null, center);
  assert.ok(camera.quaternion.equals(rotation) && camera.position.equals(eye));
  controls.update();
  assert.ok(camera.quaternion.angleTo(rotation) < 1e-6);
  assert.ok(camera.position.distanceTo(eye) < 1e-8);
  controls.dollyIn(0.9);
  controls.update();
  assert.ok(camera.quaternion.angleTo(rotation) < 1e-6);
  controls.rotateLeft(0.1);
  controls.update();
  assert.ok(camera.quaternion.angleTo(rotation) > 0.09);
  controls.reset();
  assert.ok(camera.quaternion.angleTo(rotation) < 1e-6);
  assert.ok(camera.position.distanceTo(eye) < 1e-8);

  // The mixer can roll the camera after controls were attached. A wheel
  // event starts a gesture before applying the first dolly.
  camera.rotateZ(Math.PI / 2);
  const rolled = camera.quaternion.clone();
  controls.dispatchEvent({type: 'start'});
  controls.dollyIn(0.9);
  controls.dispatchEvent({type: 'end'});
  assert.ok(camera.quaternion.angleTo(rolled) < 1e-6, 'first dolly must preserve animated roll');
  assert.ok(Camera === THREE.PerspectiveCamera ? camera.position.distanceTo(eye) > 0.01 : camera.zoom !== 1);
  controls.reset();
  assert.ok(camera.quaternion.angleTo(rotation) < 1e-6, 'reset must restore the original roll');
  assert.ok(camera.position.distanceTo(eye) < 1e-8);
  assert.equal(camera.zoom, 1);

  // A horizontal drag after a pose change must orbit about the new up
  // direction. Saving that view must survive a later change of orbit axis.
  camera.position.set(1, 2, 4);
  camera.quaternion.copy(rolled);
  const screenUp = () => new THREE.Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
  const axis = screenUp();
  controls.dispatchEvent({type: 'start'});
  controls.rotateLeft(0.15);
  controls.dispatchEvent({type: 'end'});
  assert.ok(Math.abs(camera.quaternion.angleTo(rolled) - 0.15) < 1e-6);
  assert.ok(screenUp().distanceTo(axis) < 1e-6);
  controls.saveState();
  const savedPosition = camera.position.clone(), savedRotation = camera.quaternion.clone();
  camera.rotation.set(0, 0, Math.PI);
  const inverted = camera.quaternion.clone();
  controls.dispatchEvent({type: 'start'});
  controls.dollyOut(0.9);
  controls.dispatchEvent({type: 'end'});
  assert.ok(camera.quaternion.angleTo(inverted) < 1e-6);
  controls.reset();
  assert.ok(camera.quaternion.angleTo(savedRotation) < 1e-6);
  assert.ok(camera.position.distanceTo(savedPosition) < 1e-8);
}

const unsupported = fixture();
unsupported.json.animations[0].channels[0].target.extensions.KHR_animation_pointer.pointer = '/materials/0/alphaCutoff';
await assert.rejects(io.readJSON(unsupported), /perspective camera yfov/);
const invalid = await roundTrip(fixture('LINEAR', [0, 1, 0.8, 0]));
await assert.rejects(bindCameraZoom(THREE, invalid), /Invalid camera zoom/);
assert.equal(invalid.animations[0].tracks.length, 0);
console.log('Packed camera zoom, instancing, seeks and projection matrices passed.');
