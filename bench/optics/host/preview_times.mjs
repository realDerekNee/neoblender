// Measure the WebAssembly module without DOM, worker messaging or browser compositing.
// Render one warm-up, then the same step and resolve pattern as the local film studio.
import {strict as assert} from 'node:assert';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {resolve,join} from 'node:path';
import {pathToFileURL} from 'node:url';
const [directory,script,w,s,frame]=process.argv.slice(2);
const nb=await import(pathToFileURL(resolve(directory,'index.js')));
await nb.init();
nb.setAgxLut(null);
const hash=x=>createHash('sha256').update(x).digest('hex');
const width=+w, height=width*5/8, samples=+s;
const scene=new nb.Scene();
scene.eval(readFileSync(script,'utf-8'));
const look={look:'agx-punchy', exposure:.35};
const options={width,height,frame:+frame,seed:120,denoise:'guided',maxBounces:5};
const warm=scene.createPreview({...options,width:160,height:100});
warm.advance(3);warm.rgba(look);warm.free();
const film=scene.createPreview(options);
try {
 const start=performance.now();let preview_ms=null,display_ms=0, trace_ms=0,first_ms=0;
 const steps=[];
 let final,first;
 for(let i=1;i<=samples;i++){
   const begin=performance.now();
   while(film.step(4096)){}
   const drawn=performance.now();
   trace_ms+=drawn-begin;
   assert.equal(film.samples,i);
   if(i===1||i===4||i===samples){
     const done=i===samples;
     film.setDenoise(done?'guided':false);
     let pixels=film.rgba(look);
     const end=performance.now();
     display_ms+=end-drawn;
     if(i===1){first_ms=end-start;first=pixels}
     if(done){preview_ms=end-start; final=pixels}
     steps.push({spp:i,elapsed_ms:end-start,display_ms:end-drawn,filter:done?'guided':'none'});
   }
 }
 film.setDenoise(false);
 const raw=film.rgba(look);
 assert.equal(raw.length,width*height*4);
 const out={version:process.version,wasm:hash(readFileSync(join(directory,'pkg/neoblender_wasm_bg.wasm'))),
     first:hash(first),raw:hash(raw),filtered:hash(final),
     first_ms,preview_ms,trace_ms,display_ms,resolve_ms:steps.at(-1).display_ms,steps};
 console.log(JSON.stringify(out));
} finally {film.free();scene.free()}
