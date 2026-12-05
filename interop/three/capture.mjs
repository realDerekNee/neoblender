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
export async function serve(input) {
  const [filePath, query]=input.split(/\?(.*)/s);
  const abs=path.resolve(filePath), st=await fs.stat(abs);
  const root=await fs.realpath(st.isDirectory()?abs:path.dirname(abs));
  const file=st.isDirectory()?'index.html':path.basename(abs);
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
  await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
  return {url:'http://127.0.0.1:'+server.address().port+'/'+encodeURIComponent(file)+(query?'?'+query:''),close:()=>new Promise(r=>server.close(r))};
}
export async function capture(source, config, sharedBrowser) {
  const {out,frames=1,fps=60,width=640,height=480,seed=42,screenshots,headless=true}=config;
  if(!Number.isInteger(frames)||frames<1||frames>10000||!(fps>0)||width<1||height<1)throw Error('Invalid dimensions, frame count or fps');
  const local=/^https?:\/\//.test(source)?null:await serve(source);
  const url=local?local.url:source;
  let browser=sharedBrowser, context;
  const t0=performance.now(), errors=[], hookScripts=new Set(), pool={meshes:{},materials:{}}, samples=[], textures=new Map(), exact=new Set(), warns=new Map();
  try {
    browser??=await launch(headless);
    context=await browser.newContext({viewport:{width,height},deviceScaleFactor:1,serviceWorkers:'block'});
    await context.addInitScript(installCapture,{fps,seed});
    const page=await context.newPage();
    page.on('pageerror',e=>errors.push(String(e.message)));
    await page.route('**/*',async route=>{
      const req=route.request(), u=req.url();
      if(req.resourceType()!=='script'&&!/\.(m?js)(?:\?|$)/.test(u))return route.continue();
      try {
        const res=await route.fetch();
        let body=await res.text(), n=0;
        if(body.includes('isWebGLRenderer')) {
          body=body.replace(/this\.render\s*=\s*function\s*\(\s*([\w$]+)\s*,\s*([\w$]+)\s*\)\s*\{/g,(m,s,c)=>{
            n++;return m+'globalThis.__NB_CAPTURE_RENDER?.(this,'+s+','+c+');';
          });
        }
        if(n) {hookScripts.add(u);await route.fulfill({response:res,body});}
        else await route.fulfill({response:res});
      } catch(e){errors.push('Script fetch: '+u+' '+e.message);try{await route.continue();}catch{}}
    });
    await page.goto(url,{waitUntil:'load',timeout:60000});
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
          const asset=s[kind][o[prop]], key=kind+'_'+sha(JSON.stringify(asset));
          pool[kind][key]??=asset;o[prop]=key;
        }
      }
      delete s.meshes;delete s.materials;delete s.score;
      s.frame=i;s.capture_ms=performance.now()-t;
      samples.push(s);
      for(const x of result.exact)exact.add(x);
      for(const w of result.warnings)warns.set(w.category+':'+w.detail,w);
      for(const tx of result.textures)textures.set(tx.key,tx);
      if(screenshots){
        const rect=result.rect;
        const clip=rect&&rect.x>=0&&rect.y>=0&&rect.width>0&&rect.height>0&&rect.x+rect.width<=width&&rect.y+rect.height<=height?rect:undefined;
        await page.screenshot({path:path.join(screenshots,`frame-${String(i).padStart(5,'0')}.png`),clip});
      }
    }
    const texDir=out+'.assets', textureList=[];
    if(textures.size)await fs.mkdir(texDir,{recursive:true});
    for(const {png,...tx} of textures.values()){
      const filename=sha(tx.key)+'.png';
      await fs.writeFile(path.join(texDir,filename),Buffer.from(png.split(',')[1],'base64'));
      textureList.push({...tx,file:path.basename(texDir)+'/'+filename});
    }
    const bundle={format:'neoblender-three-capture-v1',fps,width,height,source,seed,...pool,frames:samples,textures:textureList,
      report:{wall_ms:performance.now()-t0,hooked_scripts:[...hookScripts],exact:[...exact],approximate:[...warns.values()].filter(w=>w.category==='approximate').map(w=>w.detail),skipped:[...warns.values()].filter(w=>w.category==='skipped').map(w=>w.detail),errors}};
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
      const k=args[i].replace(/^--/,'');if(!['out','frames','fps','width','height','screenshots','seed'].includes(k)||args[i+1]===undefined)throw Error('Unknown or missing option: '+args[i]);
      c[k]=['frames','fps','width','height','seed'].includes(k)?Number(args[i+1]):args[i+1];
    }
    const b=await capture(source,c);
    console.log(JSON.stringify({out:c.out,frames:b.frames.length,meshes:Object.keys(b.meshes).length,materials:Object.keys(b.materials).length,report:b.report},null,2));
  }catch(e){console.error(e.stack);process.exitCode=1;}
}
