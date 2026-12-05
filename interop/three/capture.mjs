#!/usr/bin/env node
import { chromium } from 'playwright-core';
import { installCapture } from './browser-capture.mjs';
import { createServer } from 'node:http';
import { createHash } from 'node:crypto';
import { promises as fs, existsSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';

const here=path.dirname(fileURLToPath(import.meta.url));
const mime={'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.json':'application/json','.css':'text/css','.png':'image/png','.jpg':'image/jpeg','.wasm':'application/wasm','.svg':'image/svg+xml','.hdr':'application/octet-stream','.glb':'model/gltf-binary'};
const sha=x=>createHash('sha256').update(x).digest('hex').slice(0,24);
export async function serve(input, projectRoot) {
  const [filePath, query]=input.split(/\?(.*)/s);
  const localPath=filePath.startsWith('file:')?fileURLToPath(filePath):filePath;
  const abs=path.resolve(localPath), st=await fs.stat(abs);
  const root=await fs.realpath(projectRoot|| (st.isDirectory()?abs:path.dirname(abs)));
  const target=await fs.realpath(st.isDirectory()?path.join(abs,"index.html"):abs);
  if(!target.startsWith(root+path.sep))throw Error("Input outside explicit project root");
  const file=path.relative(root,target).split(path.sep).map(encodeURIComponent).join("/");
  const deps=await fs.realpath(path.join(here,'node_modules'));
  const server=createServer(async(req,res)=>{
    try {
      const u=decodeURIComponent(new URL(req.url,'http://localhost').pathname);
      const isDep=u.startsWith('/__nb_deps/'), base=isDep?deps:root;
      let p=path.resolve(base,'.'+(isDep?u.slice('/__nb_deps'.length):u));
      if(!(p===base||p.startsWith(base+path.sep)))throw Error('path outside served tree');
      if((await fs.stat(p)).isDirectory())p=path.join(p,'index.html');
      p=await fs.realpath(p);
      if(!p.startsWith(base+path.sep))throw Error('symlink outside served tree');
      res.setHeader('Content-Type',mime[path.extname(p)]||'application/octet-stream');
      res.end(await fs.readFile(p));
    } catch {res.statusCode=404;res.end('Not found');}
  });
  await new Promise((resolve,reject)=>{
    const failed=e=>reject(new Error('Cannot start the local capture server on 127.0.0.1: '+e.message+
      '. Allow local loopback listening and Chrome launch in your execution environment; then retry.',{cause:e}));
    server.once('error',failed);
    server.listen(0,'127.0.0.1',()=>{server.removeListener('error',failed);resolve();});
  });
  return {url:'http://127.0.0.1:'+server.address().port+'/'+file+(query?'?'+query:''),close:()=>new Promise(r=>server.close(r))};
}
export async function capture(source, config, sharedBrowser) {
  const {out,frames=1,fps=60,width=640,height=480,seed=42,screenshots,headless=true,root,settle=0,maxPoints=50000,assetMirror=null}=config;
  if(!Number.isInteger(frames)||frames<1||frames>10000||!(fps>0)||width<1||height<1)throw Error('Invalid dimensions, frame count or fps');
  const local=/^https?:\/\//.test(source)?null:await serve(source,root);
  const url=local?local.url:source;
  let browser=sharedBrowser, context;
  const t0=performance.now(), errors=[], hookScripts=new Set(), mirrored=new Set(), pool={meshes:{},materials:{}}, refs={meshes:new Map(),materials:new Map()}, samples=[], textures=new Map(), environments=new Map(), exact=new Set(), warns=new Map();
  try {
    browser??=await launch(headless);
    context=await browser.newContext({viewport:{width,height},deviceScaleFactor:1,serviceWorkers:'block'});
    await context.addInitScript(installCapture,{fps,seed,maxPoints});
    const page=await context.newPage();
    page.on('pageerror',e=>errors.push(String(e.message)));
    page.on('requestfailed',r=>errors.push('Request failed: '+r.url()+' '+r.failure()?.errorText));
    page.on('response',r=>{if(r.status()>=400&&!r.url().endsWith('/favicon.ico'))errors.push('HTTP '+r.status()+' '+r.url());});
    await page.route('**/*',async route=>{
      const req=route.request(), u=req.url();
      if(assetMirror&&Object.hasOwn(assetMirror,u)){
        const file=assetMirror[u],body=await fs.readFile(file);mirrored.add(u);
        return route.fulfill({body,contentType:mime[path.extname(file)]||'application/octet-stream',headers:{'access-control-allow-origin':'*'}});
      }
      if(req.resourceType()!=='script'&&!/\.(m?js)(?:\?|$)/.test(u))return route.continue();
      try {
        const res=await route.fetch();
        let body=await res.text(), n=0;
        if(body.includes('isWebGLRenderer')) {
          body=body.replace(/(fromScene\( scene, sigma = 0,[\s\S]*?)(return cubeUVRenderTarget;)/g,(m,a,b)=>{n++;return a+'globalThis.__NB_CAPTURE_PMREM?.(this._renderer,cubeUVRenderTarget);'+b;});
          body=body.replace(/this\.render\s*=\s*function\s*\(\s*([\w$]+)\s*,\s*([\w$]+)\s*\)\s*\{/g,(m,s,c)=>{
            n++;return m+'globalThis.__NB_CAPTURE_RENDER?.(this,'+s+','+c+');';
          });
        }
        if(u.includes("UnrealBloomPass.js"))body=body.replace(/render\(\s*renderer, writeBuffer, readBuffer, deltaTime, maskActive\s*\)\s*\{/g,m=>{n++;return m+"globalThis.__NB_CAPTURE_BLOOM?.(this);";});
        if(n) {hookScripts.add(u);await route.fulfill({response:res,body});}
        else await route.fulfill({response:res});
      } catch(e){errors.push('Script fetch: '+u+' '+e.message);try{await route.continue();}catch{}}
    });
    await page.goto(url,{waitUntil:'load',timeout:60000});
    if(settle>0){
      // Original pages often render a floor before async GLTF/HDR assets load.
      // Wait for asset request quiescence and the requested additional wall
      // grace interval, without advancing their simulated animation clock.
      try{await page.waitForLoadState('networkidle',{timeout:45000});}catch(e){errors.push('Network did not settle: '+e.message);}
      await new Promise(r=>setTimeout(r,settle));
    }
    // Allow async asset loaders to settle. A capture with no render is an error,
    // not a successful conversion of an empty scene.
    try { await page.waitForFunction(()=>globalThis.__NB_STATE?.().hasSnapshot||globalThis.__NB_STATE?.().pending>0,{},{polling:50,timeout:30000}); }
    catch(e) { throw Error('No initial renderer/RAF after loading: '+JSON.stringify({hooks:[...hookScripts],errors,state:await page.evaluate(()=>globalThis.__NB_STATE?.()).catch(()=>null)})); }
    if(screenshots)await fs.mkdir(screenshots,{recursive:true});
    for(let i=0;i<frames;i++){
      const t=performance.now();
      let result=await page.evaluate(i=>globalThis.__NB_STEP(i),i);
      for(let retry=0;!result.snapshot&&retry<30;retry++){
        await new Promise(r=>setTimeout(r,250));
        result=await page.evaluate(i=>globalThis.__NB_STEP(i),i);
      }
      if(!result.snapshot)throw Error('No visible WebGLRenderer triangle scene captured: '+JSON.stringify({hooks:[...hookScripts],errors,warnings:result.warnings}));
      const s=result.snapshot;
      for(const o of Object.values(s.objects)){
        for(const [prop,kind] of [['mesh_id','meshes'],['material_id','materials']]){
          const id=o[prop],asset=s[kind][id];
          if(asset){const key=kind+'_'+sha(JSON.stringify(asset));pool[kind][key]??=asset;refs[kind].set(id,key);}
          const key=refs[kind].get(id);if(!key)throw Error('Missing compact snapshot asset: '+kind+' '+id);
          o[prop]=key;
        }
      }
      delete s.meshes;delete s.materials;delete s.score;
      s.frame=i;s.capture_ms=performance.now()-t;
      samples.push(s);
      for(const x of result.exact)exact.add(x);
      for(const w of result.warnings)warns.set(w.category+':'+w.detail,w);
      for(const tx of result.textures)textures.set(tx.key,tx);
      for(const env of result.environments??[])environments.set(env.key,env);
      if(screenshots){
        const rect=result.rect;
        const clip=rect&&rect.x>=0&&rect.y>=0&&rect.width>0&&rect.height>0&&rect.x+rect.width<=width&&rect.y+rect.height<=height?rect:undefined;
        await page.screenshot({path:path.join(screenshots,`frame-${String(i).padStart(5,'0')}.png`),clip});
      }
    }
    const texDir=out+'.assets', textureList=[], environmentList=[];
    if(textures.size||environments.size)await fs.mkdir(texDir,{recursive:true});
    for(const {rgbe,...env} of environments.values()){
      const filename=sha(env.key)+'.hdr', dest=path.resolve(texDir,filename);
      const pixels=Buffer.from(rgbe,'base64');
      if(pixels.length!==env.width*env.height*4)throw Error('Invalid environment size');
      const parts=[Buffer.from('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y '+env.height+' +X '+env.width+'\n')];
      // RGBE scanline RLE with literal channel packets, compatible with
      // NeoBlender, Blender and three.js HDR loaders.
      for(let y=0;y<env.height;y++){
        parts.push(Buffer.from([2,2,env.width>>8,env.width&255]));
        for(let c=0;c<4;c++)for(let x=0;x<env.width;){const n=Math.min(128,env.width-x),buf=Buffer.alloc(n+1);buf[0]=n;for(let j=0;j<n;j++)buf[j+1]=pixels[4*(y*env.width+x+j)+c];parts.push(buf);x+=n;}
      }
      await fs.writeFile(dest,Buffer.concat(parts));
      for(const f of samples)if(f.environmentRef===env.key)f.environment.hdri_path=dest;
      environmentList.push({...env,file:path.basename(texDir)+'/'+filename});
    }
    const texturePaths=new Map();
    for(const {png,...tx} of textures.values()){
      const filename=sha(tx.key)+'.png';
      await fs.writeFile(path.join(texDir,filename),Buffer.from(png.split(',')[1],'base64'));
      textureList.push({...tx,file:path.basename(texDir)+'/'+filename});
      texturePaths.set('@texture:'+tx.key,path.resolve(texDir,filename));
    }
    for(const material of Object.values(pool.materials))if(material.maps)for(const map of Object.values(material.maps))if(map?.path&&texturePaths.has(map.path))map.path=texturePaths.get(map.path);
    for(const f of samples){const m=f.environment.camera_background_map;if(m&&texturePaths.has(m.path))m.path=texturePaths.get(m.path);}
    const bundle={format:'neoblender-three-capture-v1',fps,width,height,source,seed,...pool,frames:samples,textures:textureList,environments:environmentList,
      report:{wall_ms:performance.now()-t0,hooked_scripts:[...hookScripts],mirrored_assets:[...mirrored],exact:[...exact],approximate:[...warns.values()].filter(w=>w.category==='approximate').map(w=>w.detail),skipped:[...warns.values()].filter(w=>w.category==='skipped').map(w=>w.detail),errors}};
    await fs.mkdir(path.dirname(path.resolve(out)),{recursive:true});
    await fs.writeFile(out,JSON.stringify(bundle));
    return bundle;
  } finally {await context?.close();if(!sharedBrowser)await browser?.close();await local?.close();}
}
export async function launch(headless=true){
  const executablePath=process.env.NEOBLENDER_CHROME||['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome','/usr/bin/google-chrome','/usr/bin/chromium'].find(p=>existsSync(p));
  return chromium.launch({executablePath,headless,args:['--enable-webgl','--use-gl=angle','--use-angle='+ (process.env.NEOBLENDER_ANGLE||'swiftshader'),'--enable-unsafe-swiftshader']});
}
if(process.argv[1]&&path.resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  try{
    const [source,...args]=process.argv.slice(2);
    if(!source)throw Error('Usage: capture.mjs <url|directory|index.html> --out capture.json [--frames N --fps N --width N --height N --screenshots dir --seed N]');
    let c={out:'capture.json'};
    for(let i=0;i<args.length;i+=2){
      const k=args[i].replace(/^--/,'');if(!['out','frames','fps','width','height','screenshots','seed','root','settle','maxPoints'].includes(k)||args[i+1]===undefined)throw Error('Unknown or missing option: '+args[i]);
      c[k]=['frames','fps','width','height','seed','settle','maxPoints'].includes(k)?Number(args[i+1]):args[i+1];
    }
    const b=await capture(source,c);
    console.log(JSON.stringify({out:c.out,frames:b.frames.length,meshes:Object.keys(b.meshes).length,materials:Object.keys(b.materials).length,report:b.report},null,2));
  }catch(e){console.error(e.stack);process.exitCode=1;}
}
