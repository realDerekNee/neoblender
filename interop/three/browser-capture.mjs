// Executed in an isolated browser context before any project code.
// No project-specific globals or scene edits are required. The renderer hook
// is inserted into the WebGLRenderer constructor's two-argument render method.
export function installCapture({ fps, seed, maxPoints=50000 }) {
  const nativeDate = Date;
  const epoch = 1700000000000;
  let clock = 0, rafId = 0, rng = seed >>> 0, queue = new Map();
  function FixedDate(...args) {
    if(!new.target) return new nativeDate(epoch+clock).toString();
    return Reflect.construct(nativeDate,args.length?args:[epoch+clock],new.target);
  }
  FixedDate.prototype=nativeDate.prototype;
  Object.setPrototypeOf(FixedDate,nativeDate);
  FixedDate.now=()=>epoch+clock;
  globalThis.Date = FixedDate;
  Object.defineProperty(performance, 'now', { value: () => clock, configurable: true });
  Math.random = () => {
    rng = (rng + 0x6D2B79F5) >>> 0;
    let t = Math.imul(rng ^ rng >>> 15, 1 | rng);
    t ^= t + Math.imul(t ^ t >>> 7, 61 | t);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
  globalThis.requestAnimationFrame = fn => { queue.set(++rafId, fn); return rafId; };
  globalThis.cancelAnimationFrame = id => queue.delete(id);
  const C = v => [v.x, -v.z, v.y];
  const v3 = a => [a.x, a.y, a.z];
  const col = c => c?.isColor ? [c.r,c.g,c.b] : [0.8,0.8,0.8];
  const finite = (v, d=0) => Number.isFinite(v) ? v : d;
  const round = v => Math.abs(v) < 1e-10 ? 0 : Number(v.toPrecision(10));
  const clean = a => a.map(round);
  const clamp = (v, a=0, b=1) => Math.max(a, Math.min(b, finite(v)));
  const warnMap = new Map(), exact = new Set();
  const warn = (category, detail) => warnMap.set(category + ': ' + detail, {category, detail});
  let calls=0, best=null, last=null, armed=true, canvas=null;
  const identity = () => ({translation:[0,0,0],rotation_deg:[0,0,0],scale:[1,1,1]});
  function trs(m, o) {
    const p=o.position.clone(), q=o.quaternion.clone(), s=o.scale.clone();
    m.decompose(p,q,s);
    const m2=m.clone().compose(p,q,s);
    const shear=m.elements.some((v,i)=>Math.abs(v-m2.elements[i])>1e-5*Math.max(1,Math.abs(v)));
    const {x,y,z,w}=q;
    // q' = C q C^-1; NeoBlender's Euler degrees are Rz Ry Rx.
    const a=x,b=-z,c=y,d=w;
    return {shear, transform:{
      translation:clean(C(p)),
      rotation_deg:clean([
        Math.atan2(2*(d*a+b*c),1-2*(a*a+b*b)),
        Math.asin(clamp(2*(d*b-c*a),-1,1)),
        Math.atan2(2*(d*c+a*b),1-2*(b*b+c*c))
      ].map(v=>v*180/Math.PI)),
      scale:clean([s.x,s.z,s.y])
    }};
  }
  function baseMaterial(m) {
    const color=col(m?.color);
    const type=m?.type || 'UnknownMaterial';
    const basic=m?.isMeshBasicMaterial;
    if(!m?.isMeshStandardMaterial && !basic) warn('approximate', type + ': approximated by Principled material');
    if(m?.isShaderMaterial || m?.isRawShaderMaterial) {
      warn('approximate', type + ': custom GLSL is not executed by the native path tracer; constant emissive fallback');
      const c=m.uniforms?.color?.value || m.uniforms?.uColor?.value;
      return {name:m.name||type,base_color:[0,0,0],metallic:0,roughness:1,ior:1.5,transmission:0,clearcoat:0,clearcoat_roughness:0.03,emission:col(c),emission_strength:1,alpha:clamp(m.opacity??1)};
    }
    if(m?.isMeshPhysicalMaterial) {
      exact.add('Principled base color, metallic, roughness, IOR, transmission, clearcoat and emission');
      if(m.transmission>0) {
        exact.add('Physical thickness and attenuation parameters recorded');
        if(m.thickness>0)warn('approximate','Positive physical thickness replays nominal Beer–Lambert attenuation, not actual screen-space refraction or nested solid path length');
        if(m.thickness===0&&(m.roughness>0.001||m.transmission<0.999||m.clearcoat>0.001))warn('approximate','Partially transmitting or rough zero-thickness sheet still uses solid BSDF');
      }
      if(m.sheen>0) warn('skipped','Physical sheen lobe');
      if(m.iridescence>0) warn('skipped','Physical iridescence lobe');
      if(m.anisotropy>0) warn('skipped','Physical anisotropy lobe');
      if(m.dispersion>0) warn('skipped','Physical dispersion');
    }
    for(const k of ['lightMap','displacementMap','bumpMap','transmissionMap','clearcoatMap','thicknessMap','sheenColorMap','iridescenceMap']) {
      if(m?.[k]) warn('skipped',type+': '+k+' is not consumed by the core IR');
    }
    if(m?.alphaTest>0) exact.add('Alpha cutout threshold captured');
    if(m?.wireframe) warn('skipped',type+': wireframe raster mode');
    if(m?.onBeforeCompile && !String(m.onBeforeCompile).includes('/* shaderobject, renderer */') && !/^onBeforeCompile\s*\([^)]*\)\s*\{\s*\}$/.test(String(m.onBeforeCompile))) warn('approximate',type+': custom onBeforeCompile shader changes are not mapped');
    if(m?.isMeshStandardMaterial) exact.add('MeshStandardMaterial core PBR parameters');
    return {
      name:m?.name||type,
      base_color:clean(basic?[0,0,0]:color),
      metallic:clamp(m?.metalness??0),
      roughness:clamp(m?.roughness??(m?.shininess ? Math.sqrt(2/(m.shininess+2)) : .7)),
      ior:Math.max(1,Math.min(4,finite(m?.ior,1.5))),
      transmission:clamp(m?.transmission??0),
      clearcoat:clamp(m?.clearcoat??0),
      clearcoat_roughness:clamp(m?.clearcoatRoughness??.03),
      emission:clean(basic?color:(m?.emissive?col(m.emissive):[0,0,0])),
      emission_strength:basic?1:Math.max(0,finite(m?.emissiveIntensity,0)),
      alpha:clamp(m?.transparent||m?.alphaTest>0?m.opacity:1),
      ...(m?.isMeshPhysicalMaterial&&m.transmission>0?{thickness:finite(m.thickness,0),attenuation_distance:Number.isFinite(m.attenuationDistance)?m.attenuationDistance:null,attenuation_color:col(m.attenuationColor)}:{})
    };
  }
  const textures = new Map(), sentTextures=new Set();
  function textureData(tex) {
    if(!tex) return null;
    const key=tex.uuid+':'+tex.version;
    if(textures.has(key)) return textures.get(key);
    const image=tex.image;
    let result=null;
    try {
      if(!image) throw new Error('missing image');
      const width=image.width||image.videoWidth, height=image.height||image.videoHeight;
      if(!width||!height||width>16384||height>16384)throw new Error("invalid or too-large texture dimensions");
      const c=document.createElement('canvas');c.width=width;c.height=height;const ctx=c.getContext('2d',{willReadFrequently:true});
      if(image.data && image.width && image.height) {
        // ordinary unsigned byte RGBA data textures only; float/HDR maps are not color maps
        if(!(image.data instanceof Uint8Array || image.data instanceof Uint8ClampedArray) || image.data.length!==image.width*image.height*4) throw new Error('unsupported data texture format');
        const c2=document.createElement('canvas');c2.width=image.width;c2.height=image.height;
        c2.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(image.data),image.width,image.height),0,0);
        ctx.drawImage(c2,0,0,width,height);
      } else ctx.drawImage(image,0,0,width,height);
      result={key,width,height,png:c.toDataURL('image/png'),name:tex.name||image.src||tex.uuid,colorSpace:tex.colorSpace||''};
    } catch(e) {warn('skipped','Unreadable sampled material texture: '+(tex.name||key)+' ('+String(e.message)+')');}
    if(result)textures.set(key,result);
    return result;
  }
  function imageMap(tex, data) {
    if(!data)return null;
    if(tex.matrixAutoUpdate)tex.updateMatrix();
    return {path:'@texture:'+data.key,transform:tex.matrix.elements.slice(),wrap_s:tex.wrapS,wrap_t:tex.wrapT,flip_y:!!tex.flipY,srgb:tex.colorSpace==='srgb',channel:tex.channel??0,nearest:tex.magFilter===1003};
  }
  function attr3(a,i) {return [a.getX(i),a.getY(i),a.getZ(i)];}
  function buildMeshes(o, matrix, transform, output, rendererCamera, instance, instanceColor) {
    const g=o.geometry, pos=g?.attributes?.position;
    if(!pos || pos.count<3) {warn('skipped','Mesh missing position buffer: '+o.name);return;}
    // Mesh.getVertexPosition() includes morph influence and, for SkinnedMesh, bone deformation.
    const deformed=!!o.isSkinnedMesh || !!o.morphTargetInfluences?.some(w=>w!==0);
    if(o.isSkinnedMesh) {o.skeleton?.update();exact.add('Skinned mesh deformation sampled at every captured frame');warn('approximate','Skinned mesh bone matrices and morph weights are preserved as baked pose metadata; editable rig not reconstructed');}
    if(o.morphTargetInfluences?.length) {exact.add('Morph weights and evaluated vertex positions sampled per frame');warn('approximate','Morph targets baked to evaluated mesh samples rather than editable channels');}
    const target=o.position.clone(), points=[], normals=[], attrN=g.attributes.normal;
    const baked=transform.shear;
    if(baked)warn('approximate','Non-TRS/sheared world matrix baked into geometry');
    for(let i=0;i<pos.count;i++){
      if(deformed && o.getVertexPosition)o.getVertexPosition(i,target);else target.set(...attr3(pos,i));
      if(baked)target.applyMatrix4(matrix);
      points.push(clean(C(target)));
      if(attrN && !deformed && !baked){const n=target.set(...attr3(attrN,i));normals.push(clean(C(n)));}
    }
    const index=g.index, count=index?.count||pos.count, drawStart=g.drawRange?.start||0;
    const drawEnd=Math.min(count,drawStart+(Number.isFinite(g.drawRange?.count)?g.drawRange.count:count));
    const groups=Array.isArray(o.material)?g.groups:[{start:0,count,materialIndex:0}];
    if(!groups.length){warn('skipped','Multi-material mesh with no draw groups: '+o.name);return;}
    const id=o.uuid+(instance===null?'':':instance'+instance);
    for(let gi=0;gi<groups.length;gi++){
      const grp=groups[gi], m=Array.isArray(o.material)?o.material[grp.materialIndex]:o.material;
      if(!m || !m.visible)continue;
      // glTF stylized outlines often use an expanded mesh with BackSide-only
      // material. Native triangles are two-sided; retaining these shells
      // would hide the actual textured model. Preserve the primary model and
      // explicitly omit only recognizable outline/silhouette backface shells.
      if(m.side!==2&&/outline|silhouette/i.test(m.name||'')){warn('skipped','Single-sided outline shell omitted; two-sided native triangles would occlude the textured model');continue;}
      if(m.side===1)warn('approximate','BackSide-only material rendered as ordinary two-sided native triangles');
      const bm=baseMaterial(m), ca=m.vertexColors?g.attributes.color:null;
      const slots={base_color:'map',roughness:'roughnessMap',metallic:'metalnessMap',emissive:'emissiveMap',alpha:'alphaMap',normal:'normalMap',ao:'aoMap'};
      const mapData={}, maps={};
      for(const [slot,k] of Object.entries(slots)){const data=textureData(m[k]);if(data){mapData[slot]=data;maps[slot]=imageMap(m[k],data);}}
      const uvChannels=[...new Set(Object.values(maps).map(x=>x.channel))];
      const uvChannel=uvChannels.includes(0)?0:uvChannels[0]??0;
      const attrUv=g.attributes[uvChannel===0?'uv':'uv'+uvChannel];
      const extraChannel=uvChannels.find(x=>x!==uvChannel),attrUvExtra=extraChannel===undefined?null:g.attributes['uv'+extraChannel];
      for(const [slot,ma] of Object.entries(maps)){
        if(!(ma.channel===uvChannel&&attrUv||ma.channel===extraChannel&&attrUvExtra)){warn('skipped','Unsupported/missing UV channel '+ma.channel+' for '+slot);delete maps[slot];}
        else {ma.uv_set=ma.channel===uvChannel?0:1;exact.add('Full-resolution '+slot+' image with source UV channel, UV transform, wrap and color space');}
      }
      const td=mapData.base_color;
      if(Object.keys(maps).length||m.alphaTest>0||m.isMeshBasicMaterial){bm.maps={...maps,normal_scale:m.normalScale?[m.normalScale.x,m.normalScale.y]:[1,1],ao_strength:m.aoMapIntensity??1,alpha_test:m.alphaTest??0,transparent:!!m.transparent,unlit:!!m.isMeshBasicMaterial};}
      if(ca)warn('approximate','Vertex colors baked to per-triangle palette');
      if(instanceColor)exact.add('InstancedMesh colors multiply the base color');
      const bins=new Map(), start=Math.max(drawStart,grp.start),end=Math.min(drawEnd,grp.start+grp.count);
      for(let k=start;k+2<end;k+=3){
        let tri=[k,k+1,k+2].map(i=>index?index.getX(i):i);
        if(tri.some(i=>i>=points.length))continue;
        if(baked&&matrix.determinant()<0)[tri[1],tri[2]]=[tri[2],tri[1]];
        let factor=[1,1,1];
        if(ca)factor=factor.map((v,c)=>tri.reduce((sum,i)=>sum+attr3(ca,i)[c]/3,0));
        if(instanceColor)factor=factor.map((v,c)=>v*instanceColor[c]);
        if(ca)factor=factor.map(x=>(Math.round(clamp(x)**(1/2.2)*31)/31)**2.2);
        const fields={base_color:clean(bm.base_color.map((x,i)=>x*factor[i])),emission:clean(bm.emission.map((x,i)=>x*(m.isMeshBasicMaterial?factor[i]:1)))};
        const key=JSON.stringify(fields);
        if(!bins.has(key))bins.set(key,{fields,indices:[]});
        bins.get(key).indices.push(tri);
      }
      let bi=0;
      for(const {fields,indices} of bins.values()){
        if(!indices.length)continue;
        const mid=id+':g'+gi+':p'+bi++, material={...bm,...fields};
        // Compact geometry for material groups and palette bins. For flat-shaded
        // materials duplicate triangle corners so recomputed normals remain flat.
        let pts=[], ns=[], us=[], extra=[], ts=[], lookup=new Map();
        for(const t of indices){
          const tt=t.map(i=>{
            if(!m.flatShading&&lookup.has(i))return lookup.get(i);
            const j=pts.length;lookup.set(i,j);pts.push(points[i]);if(normals.length&&!m.flatShading)ns.push(normals[i]);if(attrUv)us.push(clean([attrUv.getX(i),attrUv.getY(i)]));if(attrUvExtra)extra.push(clean([attrUvExtra.getX(i),attrUvExtra.getY(i)]));return j;
          });ts.push(tt);
        }
        output.meshes[mid]={positions:pts,normals:ns,uvs:us,extra_uvs:extra,indices:ts,smooth_angle_deg:m.flatShading?0:180};
        output.materials[mid]=material;
        output.objects[mid]={id:mid,mesh_id:mid,material_id:mid,transform:baked?identity():transform.transform,visible:true,collection:'Three.js',tags:[o.name||o.type]};
        if(td&&maps.base_color)output.textureRefs[mid]={key:td.key,baseColor:bm.base_color,emission:bm.emission,basic:!!m.isMeshBasicMaterial,matrix:m.map.matrix.elements.slice(),flipY:m.map.flipY,wrapS:m.map.wrapS,wrapT:m.map.wrapT};
      }
    }
    if(deformed || o.morphTargetInfluences?.length || o.isSkinnedMesh) {
      output.deformation[id]={morphWeights:o.morphTargetInfluences?Array.from(o.morphTargetInfluences):[],boneMatrices:o.skeleton?.boneMatrices?Array.from(o.skeleton.boneMatrices):[],boneNames:o.skeleton?.bones?.map(b=>b.name)||[]};
    }
  }
  // Linear equirectangular data textures (e.g. HDRLoader / UltraHDRLoader)
  // can use the ordinary HDR environment in the native IR. Three.js Y-up
  // equirect UV convention matches NeoBlender's Z-up azimuth after C().
  // PMREM-rendered cubeUV textures cannot be read through their original data.
  const environments=new Map(), sentEnvironments=new Set();
  // Read the actual PMREM CubeUV atlas at its largest face mip. This is
  // the source lighting field, not a screenshot or a fitted studio preset.
  globalThis.__NB_CAPTURE_PMREM=(r,target)=>{
    try{
      const tex=target.texture,key=tex.uuid+':'+tex.version;
      if(environments.has(key))return;
      const w=target.width,h=target.height,size=h/4;
      if(!Number.isInteger(size)||size<16||w<size*3)return;
      const raw=new Uint16Array(w*h*4);
      r.readRenderTargetPixels(target,0,0,w,h,raw);
      const half=v=>{const e=(v>>10)&31,m=v&1023;return (v&32768?-1:1)*(e===0?m*2**-24:e===31?0:(1+m/1024)*2**(e-15));};
      const W=size*4,H=size*2,px=new Uint8Array(W*H*4);
      function sample(x,y,z){
        const a=Math.abs(x),b=Math.abs(y),c=Math.abs(z);let face,u,v;
        if(a>c&&a>b){face=x>0?0:3;u=(x>0?z:-z)/a;v=y/a;}
        else if(c>b){face=z>0?2:5;u=(z>0?-x:x)/c;v=y/c;}
        else{face=y>0?1:4;u=-x/b;v=(y>0?-z:z)/b;}
        const X=(u*.5+.5)*(size-2)+.5+(face%3)*size;
        const Y=(v*.5+.5)*(size-2)+.5+(face>=3?size:0);
        const ix=Math.floor(X),iy=Math.floor(Y),fx=X-ix,fy=Y-iy;
        return [0,1,2].map(k=>{const get=(i,j)=>Math.max(0,half(raw[4*(j*w+i)+k]));return (1-fy)*((1-fx)*get(ix,iy)+fx*get(ix+1,iy))+fy*((1-fx)*get(ix,iy+1)+fx*get(ix+1,iy+1));});
      }
      for(let y=0;y<H;y++){const t=Math.PI*(y+.5)/H,sz=Math.cos(t),rxy=Math.sin(t);
        for(let x=0;x<W;x++){const a=(.5-(x+.5)/W)*Math.PI*2,[r,g,b]=sample(rxy*Math.cos(a),sz,-rxy*Math.sin(a)),max=Math.max(r,g,b),i=4*(y*W+x);
          if(max<1e-20)continue;const e=Math.floor(Math.log2(max))+1,k=256*2**-e;px[i]=Math.min(255,r*k);px[i+1]=Math.min(255,g*k);px[i+2]=Math.min(255,b*k);px[i+3]=e+128;
        }
      }
      let binary='';for(let i=0;i<px.length;i+=8192)binary+=String.fromCharCode(...px.subarray(i,i+8192));
      if(!px.some(x=>x))throw Error('PMREM readback is empty');
      environments.set(key,{key,width:W,height:H,rgbe:btoa(binary),name:'PMREM CubeUV '+tex.uuid});
      exact.add('Actual scene-generated PMREM largest mip read back and reprojected to HDR latitude-longitude');
    }catch(e){warn('approximate','PMREM readback unavailable: '+e.message);}
  };
  function captureEnvironment(tex) {
    if(!tex)return null;
    const key=tex.uuid+':'+tex.version;
    if(environments.has(key))return key;
    if(![303,304].includes(tex.mapping))return null;
    const img=tex.image,d=img?.data,w=img?.width,h=img?.height;
    if(!w||!h||w<8||w>32767||!(d instanceof Uint16Array||d instanceof Float32Array)||d.length!==w*h*4)return null;
    const half=v=>{const e=(v>>10)&31,m=v&1023;return (v&32768?-1:1)*(e===0?m*2**-24:e===31?0:(1+m/1024)*2**(e-15));};
    const px=new Uint8Array(w*h*4);
    for(let j=0;j<h;j++)for(let i=0;i<w;i++){
      const src=((tex.flipY?j:h-1-j)*w+i)*4,dst=(j*w+i)*4;
      const c=k=>Math.max(0,finite(d instanceof Uint16Array?half(d[src+k]):d[src+k]));
      const a=c(0),b=c(1),f=c(2),m=Math.max(a,b,f);
      if(m<1e-20)continue;
      const e=Math.floor(Math.log2(m))+1,scale=256*2**-e;
      px[dst]=Math.min(255,a*scale);px[dst+1]=Math.min(255,b*scale);px[dst+2]=Math.min(255,f*scale);px[dst+3]=e+128;
    }
    let binary='';for(let i=0;i<px.length;i+=8192)binary+=String.fromCharCode(...px.subarray(i,i+8192));
    environments.set(key,{key,width:w,height:h,rgbe:btoa(binary),name:tex.name||key});
    return key;
  }
  // PointsMaterial is a raster-only primitive. Preserve a deterministic,
  // bounded subset as camera-facing emissive quads at actual world positions.
  // Report the point count/decimation; never claim raster fog/sprite parity.
  function pointProxy(o,c,s,r,frame){
    const pos=o.geometry?.attributes?.position,m=o.material;
    if(!pos||!m?.isPointsMaterial||maxPoints<=0){warn('skipped',o.type+': no supported PointsMaterial triangle proxy');return;}
    const start=Math.max(0,o.geometry.drawRange?.start||0),end=Math.min(pos.count,start+(Number.isFinite(o.geometry.drawRange?.count)?o.geometry.drawRange.count:pos.count));
    const count=end-start,stride=Math.max(1,Math.ceil(count/maxPoints)),bins=new Map(),p=o.position.clone(),v=o.position.clone();
    const right=p.clone().set(1,0,0).transformDirection(c.matrixWorld),up=p.clone().set(0,1,0).transformDirection(c.matrixWorld);
    const tan=Math.tan((c.getEffectiveFOV?.()??c.fov??50)*Math.PI/360),ca=m.vertexColors?o.geometry.attributes.color:null;
    const color=col(m.color);
    let rendered=0;
    for(let i=start;i<end;i+=stride){
      p.set(...attr3(pos,i)).applyMatrix4(o.matrixWorld);v.copy(p).applyMatrix4(c.matrixWorldInverse);const z=-v.z;
      if(z<c.near||z>c.far)continue;
      const h=c.isOrthographicCamera?(m.size*(c.top-c.bottom)/(r.domElement.height*c.zoom))/2:
        m.size*tan*(m.sizeAttenuation ? .5 :z/r.domElement.height);
      const halfSize=h;
      let rgb=color.map((x,k)=>x*(ca?attr3(ca,i)[k]:1));
      rgb=rgb.map(x=>(Math.round(clamp(x)**(1/2.2)*7)/7)**2.2);const key=rgb.join(',');
      let b=bins.get(key);if(!b){b={rgb,positions:[],indices:[]};bins.set(key,b);}
      const n=b.positions.length;
      for(const [x,y] of [[-1,-1],[1,-1],[1,1],[-1,1]])b.positions.push(clean(C(p.clone().addScaledVector(right,x*halfSize).addScaledVector(up,y*halfSize))));
      b.indices.push([n,n+1,n+2],[n,n+2,n+3]);rendered++;
    }
    let j=0;for(const b of bins.values()){
      const id=o.uuid+':points'+j++;frame.meshes[id]={positions:b.positions,normals:[],uvs:[],indices:b.indices,smooth_angle_deg:0};
      frame.materials[id]={name:'PointsMaterial proxy',base_color:[0,0,0],metallic:0,roughness:1,ior:1.5,transmission:0,clearcoat:0,clearcoat_roughness:.03,emission:b.rgb,emission_strength:1,alpha:1,maps:{unlit:true}};
      frame.objects[id]={id,mesh_id:id,material_id:id,transform:identity(),visible:true,collection:'Three.js',tags:[o.name||o.type]};
    }
    frame.pointClouds.push({name:o.name||o.type,sourceCount:count,samplingStride:stride,proxyCount:rendered});
    warn('approximate','PointsMaterial: camera-facing emissive quad proxy, quantized colors, stride '+stride+', '+rendered+' of '+count+' source points, source point diameter (no area compensation)');
    if(stride>1)warn('skipped','Point cloud decimation: omitted '+(count-rendered)+' source points (including out-of-clip points)');
    if(m.map||m.alphaMap||m.transparent)warn('skipped','Point sprite texture / raster alpha blending');
  }
  function captureScene(r,s,c) {
    s.updateMatrixWorld(true);c.updateMatrixWorld(true);
    const frame={objects:{},meshes:{},materials:{},lights:[],cameras:[],textureRefs:{},deformation:{},environment:null,render:{},source:[],pointClouds:[],score:0};
    let ambient=[0,0,0],hasHemisphere=false,materialEnv=null,sky=null;
    s.traverseVisible(o=>{
      if(o.isMesh) {
        if(o.isSky||o.material?.name==='SkyShader'){sky=o;return;}
        if(!materialEnv){const ms=Array.isArray(o.material)?o.material:[o.material];materialEnv=ms.find(m=>m?.envMap)?.envMap||null;}
        if(o.layers && c.layers && !o.layers.test(c.layers))return;
        if(o.isInstancedMesh){
          const mat=o.matrixWorld.clone(), m=o.matrixWorld.clone(), ci=o.instanceColor;
          for(let i=0;i<o.count;i++){o.getMatrixAt(i,mat);m.multiplyMatrices(o.matrixWorld,mat);buildMeshes(o,m,trs(m,o),frame,c,i,ci?attr3(ci,i):null);}
          exact.add('InstancedMesh transforms and instance count sampled');
        } else buildMeshes(o,o.matrixWorld,trs(o.matrixWorld,o),frame,c,null,null);
        exact.add('Visible indexed/non-indexed BufferGeometry, UVs and material groups');
      } else if(o.isPoints){if(!o.layers||!c.layers||o.layers.test(c.layers))pointProxy(o,c,s,r,frame);}
      else if(o.isLine || o.isSprite) warn('skipped',o.type+': raster primitive has no triangle mesh mapping');
      if(o.isLight) {
        const intensity=Math.max(0,finite(o.intensity,1)), color=col(o.color), p=o.getWorldPosition(o.position.clone());
        if(o.isAmbientLight||o.isHemisphereLight){ambient=ambient.map((x,i)=>x+color[i]*intensity);if(o.isHemisphereLight){hasHemisphere=true;warn('approximate','HemisphereLight reduced to uniform ambient environment');}return;}
        let target=o.target?.getWorldPosition(o.position.clone());
        if(!target)target=o.position.clone().set(0,0,-1).applyMatrix4(o.matrixWorld);
        let kind, energy;
        if(o.isDirectionalLight){kind={type:'sun',direction:clean(C(target.clone().sub(p).normalize())),angle_deg:.53};energy=intensity;}
        else if(o.isPointLight){kind={type:'point',position:clean(C(p)),radius:.025};energy=intensity*4*Math.PI;}
        else if(o.isSpotLight){kind={type:'spot',position:clean(C(p)),target:clean(C(target)),spot_deg:o.angle*360/Math.PI,blend:clamp(o.penumbra)};energy=intensity*Math.PI;}
        else if(o.isRectAreaLight){kind={type:'area',position:clean(C(p)),target:clean(C(target)),size:[o.width,o.height]};energy=intensity*Math.PI*o.width*o.height;}
        else {warn('skipped',o.type+' light');return;}
        if(o.distance>0||o.decay!==undefined&&o.decay!==2)warn('approximate',o.type+': finite cutoff or custom distance decay not mapped');
        frame.lights.push({id:o.uuid,kind,color:clean(color),energy});
        warn('approximate','Light intensity converted with normalized photometric-to-radiometric scale; no absolute luminous efficacy calibration');
      }
    });
    if(!Object.keys(frame.objects).length)return null;
    const eye=c.getWorldPosition(c.position.clone()), dir=c.getWorldDirection(c.position.clone()), q=c.getWorldQuaternion(c.quaternion.clone());
    const up=c.position.clone().set(0,1,0).applyQuaternion(q), aspect=finite(c.aspect,r.domElement.width/r.domElement.height);
    let fov=c.getEffectiveFOV?.()??c.fov??50;
    if(c.isOrthographicCamera){
      const dist=Math.max(1,eye.length());const span=(c.top-c.bottom)/c.zoom;
      fov=2*Math.atan(span/(2*dist))*180/Math.PI;warn('approximate','Orthographic camera mapped to an equivalent perspective framing');
    }
    const lens=36/(2*Math.tan(fov*Math.PI/360)*Math.max(.01,aspect));
    frame.cameras.push({id:'three_camera',position:clean(C(eye)),target:clean(C(eye.clone().add(dir))),up:clean(C(up)),lens_mm:lens,sensor_width_mm:36,dof_fstop:null,dof_focus_dist:null,auto_frame:null});
    exact.add('Perspective camera world position, orientation and vertical FOV');
    frame.sourceCamera={fov,aspect,near:c.near,far:c.far,projection:c.projectionMatrix?.elements?.slice()};
    if(c.view?.enabled||c.filmOffset)warn('approximate','Off-axis or cropped camera projection is not native');
    if(c.near!==.1||c.far!==2000)warn('approximate','Source near/far planes captured in metadata; path tracer does not clip to them');
    const clear=r.getClearColor?.({copy:v=>v});
    const bg=s.background?.isColor?col(s.background):(clear?.isColor?col(clear):[0,0,0]);
    // Illumination and camera background are independent. Ambient energy is approximate.
    frame.environment={preset:s.environment?'studio_softbox':'solid',strength:s.environment?finite(s.environmentIntensity,1):1,bg_color:clean(ambient.some(x=>x>0)?ambient.map(x=>x/Math.PI):bg),hdri_path:null};
    if(!s.background?.isTexture&&!sky){
      frame.sourceBackgroundColor=clean(bg);
      let input=bg.slice();
      if(r.toneMapping===7){
        const np=Math.max(...input);
        if(np>=.76&&np<.9999){const p=.0576/(1-np)+.52,g=1-1/(.15*(p-np)+1);input=input.map(x=>Math.max(0,(x-g*np)/(1-g)*p/np));}
        const min=Math.min(...input),offset=min<.04?Math.sqrt(min/6.25)-min:.04;
        input=input.map(x=>(x+offset)/Math.max(.0001,r.toneMappingExposure));
      }
      frame.environment.camera_background=clean(input);exact.add('Independent camera background color');
    }
    if(s.fog){frame.environment.raster_fog={color:col(s.fog.color),near:s.fog.near??0,far:s.fog.far??1,density:s.fog.isFogExp2?s.fog.density:0};exact.add('Raster depth fog parameters');}
    const env=s.environment||materialEnv||s.background;
    const bgRotated=s.backgroundRotation?.toArray().slice(0,3).some(x=>x!==0);
    // A distinct HDR background must not be replaced by the lighting HDR.
    // Also isolate actual source rotation, blur, and intensity when needed.
    if((sky||s.background?.isTexture&&(s.background!==env||bgRotated||s.backgroundBlurriness>0||s.backgroundIntensity!==1||!captureEnvironment(s.background)))&&!r.getRenderTarget?.()){
      // An isolated background render, never a copy of foreground pixels.
      // Render the real texture/cube/sky with exactly this camera.
      const bs=new s.constructor();bs.background=s.background;
      bs.backgroundRotation?.copy(s.backgroundRotation);bs.backgroundIntensity=s.backgroundIntensity;
      bs.backgroundBlurriness=s.backgroundBlurriness;
      if(sky){const sk=sky.clone();sk.matrixAutoUpdate=false;sk.matrix.copy(sky.matrixWorld);bs.add(sk);}
      const oldTone=r.toneMapping,oldArmed=armed;
      try{armed=false;r.toneMapping=0;r.render(bs,c);
        const data=textureData({uuid:'background-'+calls,version:0,image:r.domElement,name:'camera background',colorSpace:'srgb'});
        if(data){frame.environment.camera_background_map={path:'@texture:'+data.key,transform:[1,0,0,0,1,0,0,0,1],wrap_s:1001,wrap_t:1001,flip_y:false,srgb:true,nearest:false};exact.add('Isolated background-only source projection');}
      }catch(e){warn('skipped','Background isolation: '+e.message);}finally{r.toneMapping=oldTone;armed=oldArmed;}
    }
    const envKey=captureEnvironment(env);
    if(envKey){frame.environmentRef=envKey;frame.environment.preset='studio_softbox';frame.environment.strength=finite(s.environmentIntensity,1);exact.add('Linear equirectangular environment pixels captured at native resolution (RGBE HDR encoding)');
      if(s.background!==env&&!frame.environment.camera_background&&!frame.environment.camera_background_map)warn('approximate','Textured illumination and visible background share the same HDR world in IR');
      if(s.environmentRotation&&s.environmentRotation.toArray().slice(0,3).some(x=>x!==0)||s.backgroundRotation&&s.backgroundRotation.toArray().slice(0,3).some(x=>x!==0))warn('approximate','HDR environment/background rotations not applied');
      if(s.backgroundBlurriness>0)warn('approximate','Background blur not reproduced');
    }else{if(s.environment||materialEnv)warn('approximate','Environment/PMREM texture or RoomEnvironment replaced by studio environment; HDR orientation and lighting are not exact');if(s.background?.isTexture&&!frame.environment.camera_background_map)warn('skipped','Textured scene background');if(materialEnv)warn('approximate','Material envMap approximated through shared world');}
    if(s.fog)warn('approximate','Raster depth fog is camera-only, not physical scattering');
    if(ambient.some(x=>x>0)){
      if(!hasHemisphere&&!envKey&&!s.environment&&!materialEnv){
        // Raster AmbientLight is diffuse irradiance, not a specular world;
        // emissive surfaces are visible but don't inject additional light.
        frame.environment.raster_lighting={ambient:clean(ambient.map(x=>x/Math.PI)),emission_visible_only:true,direct_rough:true};
        exact.add('AmbientLight diffuse-only irradiance and camera-visible material emission recorded');
        warn('approximate','Native source-light replay traces direct light and shadows on rough opaque surfaces, ideal specular/transmission paths still trace; Blender keeps its physical world/GI approximation');
      }else warn('approximate','Ambient/hemisphere illumination mapped to uniform diffuse environment');
    }
    const tone=r.toneMapping, outputColorSpace=r.outputColorSpace;
    const look=({0:'standard',1:'standard',2:'reinhard',3:'cineon',4:'aces-three',6:'agx-three',7:'neutral'})[tone]||'agx';
    if(tone===5||tone>7)warn('approximate','Custom tone mapping '+tone+' mapped to AgX');
    if(outputColorSpace!=='srgb')warn('approximate','Output color space '+outputColorSpace+' mapped to sRGB');
    frame.render={width:r.domElement.width,height:r.domElement.height,look,exposure:Math.log2(Math.max(.0001,finite(r.toneMappingExposure,1))),toneMapping:tone,outputColorSpace};
    frame.score=Object.values(frame.meshes).reduce((n,m)=>n+m.indices.length,0);
    return frame;
  }
  let bloom=null;
  globalThis.__NB_CAPTURE_BLOOM=p=>{if(armed&&p.enabled!==false)bloom={threshold:p.threshold,strength:p.strength,radius:p.radius};};
  globalThis.__NB_CAPTURE_RENDER=(r,s,c)=>{
    if(!r?.isWebGLRenderer||!c?.isCamera||!s?.traverseVisible)return;
    calls++;
    if(!armed)return;
    if(r.getRenderTarget?.())warn('approximate','EffectComposer offscreen target: sampled UnrealBloomPass is replayed; other custom postprocessing passes are not mapped');
    try {
      const snap=captureScene(r,s,c);
      if(snap && (!best || snap.score>best.score)){best=snap;canvas=r.domElement;}
      // More than one non-trivial render in a step is a rendering/composer approximation.
      if(snap && best && snap!==best && snap.score>0)warn('approximate','Multiple scene renders in one frame: largest visible triangle scene selected');
    } catch(e) {warn('skipped','Renderer snapshot error: '+String(e.message||e));}
  };
  // Avoid transferring identical rigid mesh arrays and material records for
  // every frame of a long recording. Equality here is exact serialized-value
  // equality (no probabilistic hash); the Node side retains the last reference.
  const lastAssets={meshes:new Map(),materials:new Map()};
  function compactSnapshot(snap){
    if(!snap)return snap;
    const result={...snap,meshes:{},materials:{}};
    for(const kind of ['meshes','materials'])for(const [id,asset] of Object.entries(snap[kind])){
      const serial=JSON.stringify(asset);
      if(lastAssets[kind].get(id)!==serial){result[kind][id]=asset;lastAssets[kind].set(id,serial);}
    }
    return result;
  }
  globalThis.__NB_STATE=()=>({calls,pending:queue.size,hasSnapshot:!!best||!!last,warnings:[...warnMap.values()]});
  globalThis.__NB_STEP=async frame=>{
    clock=frame*1000/fps;
    armed=true;
    const prior=best||last;best=null;bloom=null;
    const fns=[...queue.values()];queue.clear();
    for(const fn of fns){try{fn(clock);}catch(e){warn('skipped','RAF exception: '+String(e.message||e));}}
    await Promise.resolve();
    const snap=best||prior;
    if(snap&&bloom){snap.environment.bloom={...bloom};exact.add("UnrealBloomPass threshold, strength and radius sampled");}
    last=snap;
    armed=false;
    const rect=canvas?.getBoundingClientRect();
    const overlays=[...document.querySelectorAll('canvas,svg,aside,div')].filter(e=>e!==canvas&&(e.tagName==='CANVAS'||e.tagName==='SVG'||e.textContent?.trim()&&getComputedStyle(e).position==='absolute')).length;
    if(overlays>0)warn('skipped','DOM/CSS overlays or auxiliary canvases not part of the captured mesh scene');
    const freshEnvs=[...environments.values()].filter(e=>!sentEnvironments.has(e.key));freshEnvs.forEach(e=>sentEnvironments.add(e.key));
    const freshTextures=[...textures.values()].filter(t=>t&&!sentTextures.has(t.key));freshTextures.forEach(t=>sentTextures.add(t.key));
    return {snapshot:compactSnapshot(snap),environments:freshEnvs,rect:rect?{x:rect.x,y:rect.y,width:rect.width,height:rect.height}:null,
      exact:[...exact],warnings:[...warnMap.values()],calls,pending:queue.size,
      textures:freshTextures.map(({pixels,...t})=>t)};
  };
}
