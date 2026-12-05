import assert from 'node:assert/strict';
import {capture,launch} from './capture.mjs';
import {mkdtemp,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const here=path.dirname(fileURLToPath(import.meta.url)), root=await mkdtemp(path.join(tmpdir(),'nb-three-test-'));
const browser=await launch();
try {
 const run=(name,caseId)=>capture(path.join(here,'fixtures/index.html')+'?case='+caseId+'&variant=0',{out:path.join(root,name+'.json'),frames:3,fps:30,width:160,height:120,seed:42},browser);
 const a=await run('a','product'),b=await run('b','product');
 assert.equal(a.frames.length,3);assert.equal(a.report.errors.length,0);
 const pose=f=>Object.values(f.objects).map(o=>[o.mesh_id,o.material_id,o.transform]).sort((a,b)=>JSON.stringify(a).localeCompare(JSON.stringify(b)));
 assert.deepEqual(a.frames.map(pose),b.frames.map(pose),'deterministic geometry / poses');
 assert.notDeepEqual(pose(a.frames[0]),pose(a.frames[2]),'animation sampled');
 const skin=await run('skin','skin');
 assert(Object.values(skin.frames[2].deformation).some(x=>x.boneMatrices.length>0));
 assert.notDeepEqual(Object.keys(skin.frames[0].objects).map(k=>skin.frames[0].objects[k].mesh_id),Object.keys(skin.frames[2].objects).map(k=>skin.frames[2].objects[k].mesh_id));
 const tex=await run('tex','texture');assert(tex.textures.length>0);
 assert(tex.report.approximate.some(x=>x.includes('texture')));
 console.log('three capture: deterministic rigid animation, sampled skinning, texture diagnostics OK');
} finally {await browser.close();await rm(root,{recursive:true,force:true});}
