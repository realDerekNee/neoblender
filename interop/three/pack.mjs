#!/usr/bin/env node
import {NodeIO} from '@gltf-transform/core';
import {CameraPointers} from './camera-pointer.mjs';
import {ALL_EXTENSIONS,KHRTextureBasisu} from '@gltf-transform/extensions';
import {meshopt,getTextureColorSpace} from '@gltf-transform/functions';
import {encodeToKTX2} from 'ktx2-encoder';
import sharp from 'sharp';
import {MeshoptEncoder,MeshoptDecoder} from 'meshoptimizer';
import {promises as fs, readFileSync} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url));
const out=path.resolve(process.argv[2]||'three-viewer');
const original=path.join(out,'raw.glb'), packed=path.join(out,'scene.glb');
// The CLI has already decoded the source. Read just the selected frame's
// viewer metadata before allocating the GLB and the meshopt working set.
// Keep the file path for texture resolution and standalone pack.mjs calls.
const source=process.argv[3], frameIndex=Number(process.argv[4]||0), mode=process.argv[5];
async function viewerHints(){
 if(!source||mode==='--native')return [];
 if(mode==='--hints-stdin')return JSON.parse(readFileSync(0,'utf8'));
 const capture=JSON.parse(await fs.readFile(source,'utf8'));
 if(capture.format!=='neoblender-three-capture-v1')return [];
 return [capture.frames[frameIndex]||capture.frames[0],capture.textures];
}
const [frame,textures]=await viewerHints();
await Promise.all([MeshoptEncoder.ready,MeshoptDecoder.ready]);
const io=new NodeIO().registerExtensions([...ALL_EXTENSIONS,CameraPointers]).registerDependencies({'meshopt.encoder':MeshoptEncoder,'meshopt.decoder':MeshoptDecoder});
const doc=await io.read(original);
const zoom=doc.getRoot().listExtensionsUsed().find(ext=>ext instanceof CameraPointers);
const animatedCameras=new Set(zoom?.targets.values());
// Reattach preserved image thumbnails to the reverse viewer. The native
// material palette is still used by the native path tracer, not double-applied.
const txRestored=new Map();
if(frame){
  const root=path.dirname(path.resolve(source)), assets=new Map();
  for(const asset of textures??[])if(!assets.has(asset.key))assets.set(asset.key,asset);
  if(frame.sourceCamera?.fov>0)for(const camera of doc.getRoot().listCameras()){if(camera.getType()==='perspective'&&!animatedCameras.has(camera))camera.setYFov(frame.sourceCamera.fov*Math.PI/180);}
  for(const node of doc.getRoot().listNodes()){
   const ref=frame.textureRefs?.[node.getName()];
   if(!ref||typeof ref==='string'||!node.getMesh())continue;
   const asset=assets.get(ref.key);if(!asset)continue;
   let texture=txRestored.get(ref.key);
   if(!texture){
    const file=await fs.realpath(path.resolve(root,asset.file));
    if(!file.startsWith(root+path.sep))throw Error('Texture outside capture directory');
    texture=doc.createTexture(asset.name).setMimeType('image/png').setImage(await fs.readFile(file));txRestored.set(ref.key,texture);
   }
   // The geometry is split by palette bin; clone the receiving material and
   // UVs to avoid mutating shared accessors assigned to other objects.
   const mesh=node.getMesh().clone();node.setMesh(mesh);
   for(const original of [...mesh.listPrimitives()]){
    const primitive=original.clone();mesh.removePrimitive(original);mesh.addPrimitive(primitive);
    const old=primitive.getMaterial();if(!old)continue;
    const material=old.clone();primitive.setMaterial(material);
    if(ref.basic){material.setEmissiveFactor(ref.emission).setEmissiveTexture(texture);}
    else{material.setBaseColorFactor([...ref.baseColor,material.getBaseColorFactor()[3]]).setBaseColorTexture(texture);}
    const info=ref.basic?material.getEmissiveTextureInfo():material.getBaseColorTextureInfo();
    const wrap=v=>v===1000?10497:v===1002?33648:33071;
    info.setWrapS(wrap(ref.wrapS)).setWrapT(wrap(ref.wrapT));
    const base=primitive.getAttribute('TEXCOORD_0');
    if(base){const uv=base.clone(), a=[];for(let i=0;i<uv.getCount();i++){
     base.getElement(i,a);const [u,v]=a,m=ref.matrix;
     const x=m[0]*u+m[3]*v+m[6],y=m[1]*u+m[4]*v+m[7];uv.setElement(i,[x,ref.flipY?1-y:y]);
    }primitive.setAttribute('TEXCOORD_0',uv);}
   }
  }
}
// Use UASTC for both color and data maps to avoid reducing normal-map quality.
const ktxResults=[];
for(const tx of doc.getRoot().listTextures()){
 if(tx.getMimeType()==='image/ktx2')continue;
 try{
  const sourceBytes=tx.getImage();if(!sourceBytes)continue;
  const imageDecoder=async buffer=>{const {data,info}=await sharp(buffer).ensureAlpha().raw().toBuffer({resolveWithObject:true});return {data:new Uint8Array(data),width:info.width,height:info.height};};
  const bytes=await encodeToKTX2(sourceBytes,{isUASTC:true,isPerceptual:getTextureColorSpace(tx)==='srgb',generateMipmap:true,imageDecoder});
  if(bytes.length<12||bytes[0]!==0xab||bytes[1]!==0x4b)throw Error('Invalid KTX2 payload');
  tx.setImage(bytes).setMimeType('image/ktx2');
  doc.createExtension(KHRTextureBasisu).setRequired(true);
  ktxResults.push({name:tx.getName(),source:sourceBytes.length,ktx2:bytes.length});
 }catch(e){ktxResults.push({name:tx.getName(),error:e.message});}
}
await doc.transform(meshopt({encoder:MeshoptEncoder,level:'high'}));
await io.write(packed,doc);
const hasEnv=await fs.stat(path.join(out,'environment.hdr')).then(()=>true,()=>false);
const report={original_bytes:(await fs.stat(original)).size,packed_bytes:(await fs.stat(packed)).size,meshopt:true,
  camera_zoom_tracks:zoom?.targets.size??0,
  textures:doc.getRoot().listTextures().length,ktx2:ktxResults,restored_capture_textures:txRestored.size,
  lighting:source?'native glTF light mapping':'Blender COMPAT unitless light mapping (approximate)',
  environment:hasEnv?'baked native environment HDR':'Blender world not included by glTF exporter',
  limitations:['Area lights mapped to point approximation in native GLB.','Dynamic topology and material snapshots export as selected frame when not rigid.','Native GLB palette approximation; reverse viewer can reattach source texture thumbnails as KTX2.']};
await fs.writeFile(path.join(out,'conversion.json'),JSON.stringify(report,null,2));
const third=path.join(here,'node_modules/three');
await fs.mkdir(path.join(out,'three'),{recursive:true});
await fs.copyFile(path.join(here,'camera-zoom.mjs'),path.join(out,'camera-zoom.mjs'));
await fs.cp(path.join(third,'build'),path.join(out,'three/build'),{recursive:true});
await fs.cp(path.join(third,'examples/jsm'),path.join(out,'three/addons'),{recursive:true});
await fs.writeFile(path.join(out,'index.html'),`<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeoBlender scene viewer</title><style>body{margin:0;background:#181b20;color:#fff;font:14px system-ui}canvas{display:block}#label{position:absolute;top:12px;left:16px;z-index:1;background:#242932d0;padding:8px 12px;border-radius:6px}</style>
<div id="label">NeoBlender / GLB · meshopt</div>
<script type="importmap">{"imports":{"three":"./three/build/three.module.js","three/addons/":"./three/addons/"}}</script>
<script type="module">
import * as THREE from 'three';
import {bindCameraZoom} from './camera-zoom.mjs';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {KTX2Loader} from 'three/addons/loaders/KTX2Loader.js';
import {HDRLoader} from 'three/addons/loaders/HDRLoader.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
const r=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});r.setSize(innerWidth,innerHeight);r.setPixelRatio(Math.min(devicePixelRatio,2));r.toneMapping=THREE.AgXToneMapping;document.body.append(r.domElement);
const s=new THREE.Scene();s.background=new THREE.Color(0x242932);
const ktx=new KTX2Loader().setTranscoderPath('./three/addons/libs/basis/').detectSupport(r);
const loader=new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).setKTX2Loader(ktx);const g=await loader.loadAsync('./scene.glb');s.add(g.scene);
if(${hasEnv}){const tex=await new HDRLoader().loadAsync('./environment.hdr');tex.mapping=THREE.EquirectangularReflectionMapping;s.environment=tex;}
else{s.add(new THREE.HemisphereLight(0xffffff,0x555b66,1.5));}
const box=new THREE.Box3().setFromObject(g.scene), center=box.getCenter(new THREE.Vector3()), d=Math.max(.01,box.getSize(new THREE.Vector3()).length());
let importedCamera=null;g.scene.traverse(o=>{if(o.isCamera&&!importedCamera)importedCamera=o;});
const cam=importedCamera||new THREE.PerspectiveCamera(45,innerWidth/innerHeight,.001,Math.max(100,d*10));if(!importedCamera){cam.position.copy(center).add(new THREE.Vector3(d,d*.65,d));cam.lookAt(center);}
if(cam.isPerspectiveCamera){cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();}
const controls=new OrbitControls(cam,r.domElement);controls.target.copy(center);if(!importedCamera)controls.update();
const updateProjection=await bindCameraZoom(THREE,g);
let mixer=null;if(g.animations.length){mixer=new THREE.AnimationMixer(g.scene);mixer.clipAction(g.animations[0]).play();mixer.update(0);updateProjection();}
let last=performance.now();r.setAnimationLoop(now=>{const dt=Math.min(.1,(now-last)/1000);last=now;mixer?.update(dt);updateProjection();r.render(s,cam);});
window.addEventListener('resize',()=>{r.setSize(innerWidth,innerHeight);if(cam.isPerspectiveCamera){cam.aspect=innerWidth/innerHeight;cam.updateProjectionMatrix();}});
r.render(s,cam);const pixel=new Uint8Array(4);r.getContext().readPixels(Math.floor(r.domElement.width/2),Math.floor(r.domElement.height/2),1,1,r.getContext().RGBA,r.getContext().UNSIGNED_BYTE,pixel);
window.__NEOBLENDER_VIEWER_READY={objects:g.scene.children.length,animations:g.animations.length,drawCalls:r.info.render.calls,camera:cam.position.toArray(),direction:cam.getWorldDirection(new THREE.Vector3()).toArray(),bounds:[box.min.toArray(),box.max.toArray()],pixel:Array.from(pixel)};
</script></html>`);
console.log(JSON.stringify(report,null,2));
