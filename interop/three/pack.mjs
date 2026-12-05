#!/usr/bin/env node
import {NodeIO} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {meshopt} from '@gltf-transform/functions';
import {MeshoptEncoder,MeshoptDecoder} from 'meshoptimizer';
import {promises as fs} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url));
const out=path.resolve(process.argv[2]||'three-viewer');
const original=path.join(out,'raw.glb'), packed=path.join(out,'scene.glb');
await Promise.all([MeshoptEncoder.ready,MeshoptDecoder.ready]);
const io=new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({'meshopt.encoder':MeshoptEncoder,'meshopt.decoder':MeshoptDecoder});
const doc=await io.read(original);
await doc.transform(meshopt({encoder:MeshoptEncoder,level:'high'}));
await io.write(packed,doc);
const hasEnv=await fs.stat(path.join(out,'environment.hdr')).then(()=>true,()=>false);
const report={original_bytes:(await fs.stat(original)).size,packed_bytes:(await fs.stat(packed)).size,meshopt:true,
  textures:doc.getRoot().listTextures().length,ktx2:'not encoded (optional external Basis/KTX tool needed for image textures)',
  environment:hasEnv?'baked native environment HDR':'Blender world not included by glTF exporter',
  limitations:['Area lights mapped to point approximation in native GLB.','Dynamic topology and material snapshots export as selected frame when not rigid.','Native GLB does not store high-resolution image textures; source thumbnails are retained in capture assets.']};
await fs.writeFile(path.join(out,'conversion.json'),JSON.stringify(report,null,2));
const third=path.join(here,'node_modules/three');
await fs.mkdir(path.join(out,'three'),{recursive:true});
await fs.cp(path.join(third,'build'),path.join(out,'three/build'),{recursive:true});
await fs.cp(path.join(third,'examples/jsm'),path.join(out,'three/addons'),{recursive:true});
await fs.writeFile(path.join(out,'index.html'),`<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeoBlender scene viewer</title><style>body{margin:0;background:#181b20;color:#fff;font:14px system-ui}canvas{display:block}#label{position:absolute;top:12px;left:16px;z-index:1;background:#242932d0;padding:8px 12px;border-radius:6px}</style>
<div id="label">NeoBlender / GLB · meshopt</div>
<script type="importmap">{"imports":{"three":"./three/build/three.module.js","three/addons/":"./three/addons/"}}</script>
<script type="module">
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {HDRLoader} from 'three/addons/loaders/HDRLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
const r=new THREE.WebGLRenderer({antialias:true});r.setSize(innerWidth,innerHeight);r.setPixelRatio(Math.min(devicePixelRatio,2));r.toneMapping=THREE.AgXToneMapping;document.body.append(r.domElement);
const s=new THREE.Scene();s.background=new THREE.Color(0x242932);
const loader=new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);const g=await loader.loadAsync('./scene.glb');s.add(g.scene);
if(${hasEnv}){const tex=await new HDRLoader().loadAsync('./environment.hdr');tex.mapping=THREE.EquirectangularReflectionMapping;s.environment=tex;}
else{s.add(new THREE.HemisphereLight(0xffffff,0x555b66,1.5));}
const box=new THREE.Box3().setFromObject(g.scene), center=box.getCenter(new THREE.Vector3()), d=Math.max(.01,box.getSize(new THREE.Vector3()).length());
const cam=g.cameras[0]||new THREE.PerspectiveCamera(45,innerWidth/innerHeight,.001,Math.max(100,d*10));if(!g.cameras.length){cam.position.copy(center).add(new THREE.Vector3(d,d*.65,d));cam.lookAt(center);}
const controls=new OrbitControls(cam,r.domElement);controls.target.copy(center);if(!g.cameras.length)controls.update();
let mixer=null;if(g.animations.length){mixer=new THREE.AnimationMixer(g.scene);mixer.clipAction(g.animations[0]).play();}
let last=performance.now();r.setAnimationLoop(now=>{const dt=Math.min(.1,(now-last)/1000);last=now;mixer?.update(dt);r.render(s,cam);});
window.addEventListener('resize',()=>{r.setSize(innerWidth,innerHeight);if(cam.isPerspectiveCamera){cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();}});
window.__NEOBLENDER_VIEWER_READY={objects:g.scene.children.length,animations:g.animations.length};
</script></html>`);
console.log(JSON.stringify(report,null,2));
