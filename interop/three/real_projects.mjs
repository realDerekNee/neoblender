// Run original official example HTML files from an unmodified r185 checkout
// (including build, examples/jsm and page-referenced assets) plus original
// complete procedural projects. No project-code or asset substitution.
import {capture,launch} from './capture.mjs';
import {promises as fs} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url));
const reportRoot=path.resolve(process.argv[2]||'three-real-projects'), official=path.resolve(process.argv[3]||path.join(reportRoot,'official-three'));
const cases=[
 ['tokyo','webgl_animation_keyframes','Official Littlest Tokyo / AnimationMixer',3],
 ['soldier','webgl_animation_skinning_blending','Official Mixamo Soldier / SkinnedMesh',3],
 ['helmet','webgl_loader_gltf','Official DamagedHelmet PBR / GLTFLoader',1],
 ['transmission','webgl_materials_physical_transmission','Official physical transmission',1],
 ['instancing','webgl_instancing_dynamic','Official dynamic InstancedMesh Cubescape',3],
 ['bloom','webgl_postprocessing_unreal_bloom','Official Primary Ion Drive / EffectComposer',1],
 ['points','webgl_buffergeometry_points','Official 500k points',1],
 ...['kinetic','flythrough','product'].map(id=>[id,null,'Original complete procedural project',3])
];
const demos=(process.env.NB_REAL_DEMOS||'').split(',').filter(Boolean), selected=(process.env.NB_REAL_CASES||'').split(',').filter(Boolean);
await fs.mkdir(reportRoot,{recursive:true});
const resultFile=path.join(reportRoot,'captures.json');
const results=await fs.readFile(resultFile,'utf8').then(JSON.parse).catch(()=>[]);
const browser=await launch();
try{
 for(const [id,example,title,frames] of cases){
  if(selected.length&&!selected.includes(id))continue;
  const demo=demos.includes(id), count=demo?192:frames, fps=demo?24:30, root=example?official:undefined;
  const source=example?path.join(official,'examples',example+'.html'):path.join(here,'projects',id,'index.html');
  const dir=path.join(reportRoot,id);await fs.mkdir(dir,{recursive:true});
  const base='https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models';
  const assetMirror=id==='helmet'&&process.env.NB_REAL_OFFLINE_HELMET==='1'?{[base+'/model-index.json']:path.join(reportRoot,'external-assets/model-index.json'),[base+'/DamagedHelmet/glTF-Binary/DamagedHelmet.glb']:path.join(reportRoot,'external-assets/DamagedHelmet.glb')}:null;
  const item={id,title,example:example?'https://threejs.org/examples/'+example+'.html':null,source,width:1920,height:1080,demo};
  try{
   const b=await capture(source,{root,out:path.join(dir,'capture.json'),screenshots:path.join(dir,'browser'),width:1920,height:1080,frames:count,fps,settle:example?3500:0,maxPoints:id==="points"?250000:50000,assetMirror},browser);
   const f=b.frames[0];Object.assign(item,{status:'captured',frames:b.frames.length,fps,objects:Object.keys(f.objects).length,triangles:Object.values(f.objects).reduce((n,o)=>n+b.meshes[o.mesh_id].indices.length,0),uniqueMeshes:Object.keys(b.meshes).length,uniqueMaterials:Object.keys(b.materials).length,skins:Object.values(f.deformation).filter(d=>d.boneMatrices.length>0).length,pointClouds:f.pointClouds,environments:b.environments,textures:b.textures.length,wall_ms:b.report.wall_ms,frame_ms:b.frames.map(f=>f.capture_ms),...b.report});
  }catch(e){Object.assign(item,{status:'failed',error:e.stack});}
  const i=results.findIndex(r=>r.id===id);if(i>=0)results[i]=item;else results.push(item);
  await fs.writeFile(resultFile,JSON.stringify(results,null,2));
  console.log(id,item.status,item.objects||0,item.triangles||0,item.wall_ms?.toFixed(1)+'ms',item.error||'',item.errors||[]);
 }
}finally{await browser.close();}
