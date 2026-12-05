// Reproducible headless-browser corpus; writes unmodified WebGL screenshots,
// native capture IR, and machine-readable per-case timings and limitations.
import {capture,launch,serve} from './capture.mjs';
import {cases} from './fixtures/cases.mjs';
import {promises as fs} from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {performance} from 'node:perf_hooks';
const here=path.dirname(fileURLToPath(import.meta.url)), root=path.resolve(process.argv[2]||'three-suite'), frames=Number(process.env.NB_SUITE_FRAMES||3), width=320,height=240,fps=30;
const selected=process.env.NB_SUITE_CASES?cases.filter(c=>process.env.NB_SUITE_CASES.split(',').includes(c.id)):cases;
await fs.mkdir(root,{recursive:true});
const browser=await launch();const results=[];
try{
 for(const c of selected){
  const dir=path.join(root,c.id);await fs.mkdir(dir,{recursive:true});
  const input=path.join(here,'fixtures/index.html')+'?case='+c.family+'&variant='+c.variant;
  try{
   const b=await capture(input,{out:path.join(dir,'capture.json'),frames,fps,width,height,screenshots:path.join(dir,'browser')},browser);
   const item={...c,status:'captured',frames:b.frames.length,objects:Object.keys(b.frames[0].objects).length,triangles:Object.values(b.frames[0].objects).reduce((n,o)=>n+b.meshes[o.mesh_id].indices.length,0),uniqueMeshes:Object.keys(b.meshes).length,uniqueMaterials:Object.keys(b.materials).length,wall_ms:b.report.wall_ms,frame_ms:b.frames.map(f=>f.capture_ms),approximate:b.report.approximate,skipped:b.report.skipped,errors:b.report.errors};
   results.push(item);
   console.log(c.id,item.status,item.objects,item.triangles,item.wall_ms.toFixed(1)+'ms');
   // Reference path tracing separately uses the browser clock and actual elapsed
   // wall time; capture hooks are not applied to the reference renderer.
   if(['product-0','physical-0','mixer-0'].includes(c.id)){
     const server=await serve(input+'&pathtrace=1');
     const context=await browser.newContext({viewport:{width,height}});const page=await context.newPage();const errors=[];
     page.on('pageerror',e=>errors.push(e.message));
     try{
       const t=performance.now();await page.goto(server.url,{waitUntil:'load',timeout:45000});
       await page.waitForFunction(()=>window.__NB_REFERENCE_READY,{},{timeout:120000});
       await page.screenshot({path:path.join(dir,'three-gpu-pathtracer.png')});
       const measured=await page.evaluate(()=>window.__NB_REFERENCE_READY);if(measured.samples<16)throw Error('Path tracer did not reach 16 spp');
       item.browserPathTracer={status:'ok',wall_ms:performance.now()-t,spp:measured.samples,render_ms:measured.elapsed_ms,errors};
     }catch(e){item.browserPathTracer={status:'failed',error:e.message,errors};}
     finally{await context.close();await server.close();}
   }
  }catch(e){results.push({...c,status:'failed',error:e.message});console.error(c.id,e.message);}
  await fs.writeFile(path.join(root,'captures.json'),JSON.stringify(results,null,2));
 }
}finally{await browser.close();}
if(results.some(r=>r.status!=='captured'))process.exitCode=1;
