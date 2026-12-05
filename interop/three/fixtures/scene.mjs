// Original procedural examples exercising the same APIs as the official
// three.js examples listed in cases.mjs; no third-party models or scene assets.
import * as T from 'three';
const params=new URLSearchParams(location.search);
const type=params.get('case')||'product', v=+(params.get('variant')||0);
const r=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
r.setSize(innerWidth,innerHeight);r.setPixelRatio(1);r.toneMapping=T.AgXToneMapping;r.toneMappingExposure=1;
document.body.appendChild(r.domElement);
const s=new T.Scene();s.background=new T.Color(0x777e8a);
const cam=new T.PerspectiveCamera(38,innerWidth/innerHeight,.1,200);cam.position.set(4.6,3,5.5);cam.lookAt(0,.7,0);
const mat=(color,opts={})=>new T.MeshStandardMaterial({color,roughness:.4,...opts});
const add=(geo,m,x,y,z)=>{const o=new T.Mesh(geo,m);o.position.set(x,y,z);s.add(o);return o;};
const floor=add(new T.PlaneGeometry(30,30),mat(0x9e9c99,{roughness:.75}),0,-.05,0);floor.rotation.x=-Math.PI/2;
const key=new T.PointLight(0xffe6bf,65);key.position.set(2,5,3);s.add(key);
const fill=new T.PointLight(0xc6dcff,35);fill.position.set(-3,2,-2);s.add(fill);
s.add(new T.AmbientLight(0xffffff,.35));
let updates=[];
let composer=null;
const geom=[()=>new T.SphereGeometry(.9,24,16),()=>new T.TorusKnotGeometry(.62,.21,64,12),()=>new T.DodecahedronGeometry(.95,0)][v%3];
if(type==='product'){
  const o=add(geom(),mat(0xd08342,{metalness:.62,roughness:.22}),0,1,0);
  updates.push(t=>o.rotation.y=t*2);
} else if(type==='physical'){
  const m=new T.MeshPhysicalMaterial({color:0xd9f4ff,metalness:0,roughness:[.025,.12,.3][v],transmission:.98,ior:1.48,thickness:.4,clearcoat:.8});
  add(new T.SphereGeometry(1,32,24),m,0,1.02,0);add(new T.SphereGeometry(.34,20,12),mat(0xe59f18,{metalness:.85}),0,1,0);
  add(new T.TorusGeometry(.7,.09,8,32),mat(0xf0bc6b,{metalness:.9}),0,.1,0);
} else if(type==='instances'){
  const n=[24,49,100][v], g=new T.BoxGeometry(.28,.28,.28), o=new T.InstancedMesh(g,mat(0xffffff),n);s.add(o);
  const tmp=new T.Object3D(), k=Math.ceil(Math.sqrt(n));for(let i=0;i<n;i++){o.setColorAt(i,new T.Color().setHSL(i/n,.8,.45));}
  updates.push(t=>{for(let i=0;i<n;i++){tmp.position.set((i%k-(k-1)/2)*.42,.6+.4*Math.sin(i*.53+t*4),(Math.floor(i/k)-(k-1)/2)*.42);tmp.rotation.set(0,t+i*.1,0);tmp.updateMatrix();o.setMatrixAt(i,tmp.matrix);}o.instanceMatrix.needsUpdate=true;});
} else if(type==='morph'){
  const g=new T.SphereGeometry(.9,24,16), base=g.attributes.position, p=base.array.slice();
  for(let i=0;i<base.count;i++){p[3*i]*=1.1+.35*Math.cos(base.getY(i)*4);p[3*i+1]*=1.55;}
  g.morphAttributes.position=[new T.BufferAttribute(p,3)];
  const o=add(g,mat([0x385ecf,0x4abca1,0xcf426e][v]),0,1.3,0);
  updates.push(t=>{o.morphTargetInfluences[0]=.35+.34*Math.sin(t*7+v);});
} else if(type==='skin'){
  const g=new T.CylinderGeometry(.18,.34,2.6,16,12), p=g.attributes.position, joints=[],weights=[];
  g.translate(0,1.3,0);for(let i=0;i<p.count;i++){const k=T.MathUtils.clamp(p.getY(i)/1.3,0,1);joints.push(0,1,0,0);weights.push(1-k,k,0,0);}
  g.setAttribute('skinIndex',new T.Uint16BufferAttribute(joints,4));g.setAttribute('skinWeight',new T.Float32BufferAttribute(weights,4));
  const root=new T.Bone(),bone=new T.Bone();bone.position.y=1.3;root.add(bone);const o=new T.SkinnedMesh(g,mat(0x5786e1));o.add(root);o.bind(new T.Skeleton([root,bone]));s.add(o);
  updates.push(t=>{bone.rotation.z=Math.sin(t*4+.6+v)*.7;});
} else if(type==='mixer'){
  const o=add(geom(),mat(0x55b1b8),0,1,0);o.name='AnimatedMesh';
  const clip=new T.AnimationClip('Orbit',2,[new T.VectorKeyframeTrack('.position',[0,1,2],[0,1,0,1,1.5,0,0,1,0]),new T.NumberKeyframeTrack('.rotation[y]',[0,2],[0,Math.PI*(v+1)])]);
  const mixer=new T.AnimationMixer(o);mixer.clipAction(clip).play();updates.push(t=>mixer.setTime(t));
} else if(type==='camera'){
  add(geom(),mat(0xa02f47),0,1,0);add(new T.BoxGeometry(.7,.7,.7),mat(0x249ea6),1.4,.35,-.5);
  updates.push(t=>{cam.position.set(5*Math.cos(.7+t+v*.3),2.4+.4*Math.sin(t),5*Math.sin(.7+t+v*.3));cam.lookAt(0,.7,0);});
} else if(type==='geometry'){
  const g=new T.PlaneGeometry(3,3,16+v*8,16+v*8);g.rotateX(-Math.PI/2);
  const o=add(g,mat(0x379eb1,{side:T.DoubleSide}),0,.8,0),p=g.attributes.position;
  updates.push(t=>{for(let i=0;i<p.count;i++)p.setY(i,.3*Math.sin(p.getX(i)*3+p.getZ(i)*2+t*5));p.needsUpdate=true;g.computeVertexNormals();});
  } else if(type==='materialmaps'){
  const data=(r,g,b,a=255)=>{const tx=new T.DataTexture(new Uint8Array([r,g,b,a]),1,1,T.RGBAFormat,T.UnsignedByteType);tx.needsUpdate=true;return tx;};
  const o=add(geom(),mat(0xffffff,{name:'mapped',metalness:1,roughness:1,emissive:0xffffff,emissiveIntensity:1,metalnessMap:data(0,64,192),roughnessMap:data(0,64,192),emissiveMap:data(128,0,0)}),0,1,0);
  add(geom(),mat(0x000000,{name:'outline',side:T.FrontSide}),0,1,0);
} else if(type==='hdr'){
  const w=8,h=4,px=new Float32Array(w*h*4);
  for(let y=0;y<h;y++)for(let x=0;x<w;x++)px.set([2+y,x/8,.25,1],(y*w+x)*4);
  const tx=new T.DataTexture(px,w,h,T.RGBAFormat,T.FloatType);tx.mapping=T.EquirectangularReflectionMapping;tx.flipY=true;tx.colorSpace=T.LinearSRGBColorSpace;tx.needsUpdate=true;
  s.environment=tx;s.background=tx;
  if(v===1){const bg=new T.DataTexture(new Float32Array(w*h*4).fill(.25),w,h,T.RGBAFormat,T.FloatType);bg.mapping=T.EquirectangularReflectionMapping;bg.colorSpace=T.LinearSRGBColorSpace;bg.needsUpdate=true;s.background=bg;s.fog=new T.Fog(0x778899,4,16);}
  add(geom(),mat(0xdddddd,{metalness:.6}),0,1,0);
} else if(type==='texture'){
  const c=document.createElement('canvas');c.width=c.height=128;const ctx=c.getContext('2d');const colors=['#bb4b36','#eacb72','#355d8f','#f4ece2'];for(let j=0;j<8;j++)for(let i=0;i<8;i++){ctx.fillStyle=colors[(i+j*3+v)%4];ctx.fillRect(i*16,j*16,16,16);}
  const tx=new T.CanvasTexture(c);tx.colorSpace=T.SRGBColorSpace;
  add(new T.SphereGeometry(.95,32,24),mat(0xffffff,{map:tx}),0,1,0);
} else if(type==='effects'){
  const o=add(geom(),mat(0x347fe2,{emissive:0x0d2458,emissiveIntensity:.6}),0,1,0);
  const b=add(new T.BoxGeometry(.5,.5,.5),mat(0xe77726),1.3,.4,0);
  if(v===0){updates.push(t=>{o.material.color.setHSL((t+.2)%1,.8,.45);b.visible=Math.floor(t*30)%2===0;});}
  if(v===1){const g=new T.BufferGeometry(),p=[];for(let i=0;i<100;i++)p.push((Math.random()-.5)*4,Math.random()*3,(Math.random()-.5)*4);g.setAttribute('position',new T.Float32BufferAttribute(p,3));s.add(new T.Points(g,new T.PointsMaterial({color:0xffcc30,size:.08})));}
  if(v===3){
    const {EffectComposer}=await import('three/addons/postprocessing/EffectComposer.js');
    const {RenderPass}=await import('three/addons/postprocessing/RenderPass.js');
    const {UnrealBloomPass}=await import('three/addons/postprocessing/UnrealBloomPass.js');
    const {OutputPass}=await import('three/addons/postprocessing/OutputPass.js');
    o.material.emissive.set(0x2679ff);o.material.emissiveIntensity=3;
    composer=new EffectComposer(r);composer.addPass(new RenderPass(s,cam));composer.addPass(new UnrealBloomPass(new T.Vector2(innerWidth,innerHeight),.65,.45,.8));composer.addPass(new OutputPass());
  }
  if(v===2){const shader=new T.ShaderMaterial({uniforms:{color:{value:new T.Color(0xcf3080)}},vertexShader:'void main(){gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',fragmentShader:'uniform vec3 color;void main(){gl_FragColor=vec4(color,1.0);}'});b.material=shader;}
}
if(params.get('pathtrace')==='1'){
  const {WebGLPathTracer}=await import('three-gpu-pathtracer');
  updates.forEach(fn=>fn(0));const pt=new WebGLPathTracer(r);pt.renderDelay=0;pt.minSamples=16;pt.fadeDuration=0;pt.rasterizeScene=false;pt.dynamicLowRes=false;pt.tiles.set(1,1);pt.setScene(s,cam);
  const targetSamples=+(params.get("spp")||16),t0=performance.now();pt.minSamples=targetSamples;while(pt.samples<targetSamples){pt.renderSample();window.__NB_REFERENCE_PROGRESS={samples:pt.samples,compiling:pt.isCompiling,elapsed_ms:performance.now()-t0};await new Promise(resolve=>requestAnimationFrame(resolve));}
  r.getContext().finish();window.__NB_REFERENCE_READY={samples:pt.samples,elapsed_ms:performance.now()-t0};
}else{
  function loop(ts){const t=ts/1000;updates.forEach(fn=>fn(t));if(composer)composer.render(1/60);else r.render(s,cam);requestAnimationFrame(loop);}
  requestAnimationFrame(loop);
}
