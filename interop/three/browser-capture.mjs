// Executed in an isolated browser context before any project code.
// No project-specific globals or scene edits are required. The renderer hook
// is inserted into the WebGLRenderer constructor's two-argument render method.
export function installCapture({ fps, seed }) {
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
      if(m.thickness || Number.isFinite(m.attenuationDistance)) warn('approximate','Physical thickness / absorption attenuation is not represented by the existing IR');
      if(m.sheen>0) warn('skipped','Physical sheen lobe');
      if(m.iridescence>0) warn('skipped','Physical iridescence lobe');
      if(m.anisotropy>0) warn('skipped','Physical anisotropy lobe');
      if(m.dispersion>0) warn('skipped','Physical dispersion');
    }
    for(const k of ['normalMap','roughnessMap','metalnessMap','alphaMap','emissiveMap','aoMap','lightMap','displacementMap','bumpMap','transmissionMap','clearcoatMap','thicknessMap','sheenColorMap','iridescenceMap','envMap']) {
      if(m?.[k]) warn('skipped',type+': '+k+' is not consumed by the core IR');
    }
    if(m?.alphaTest>0) warn('approximate',type+': alpha test is mapped to opacity');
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
      alpha:clamp(m?.transparent?m.opacity:1)
    };
  }
  const textures = new Map();
  function textureData(tex) {
    if(!tex) return null;
    const key=tex.uuid+':'+tex.version;
    if(textures.has(key)) return textures.get(key);
    const image=tex.image;
    let result=null;
    try {
      if(!image) throw new Error('missing image');
      const width=Math.min(128,image.width||image.videoWidth||128), height=Math.min(128,image.height||image.videoHeight||128);
      const c=document.createElement('canvas');c.width=width;c.height=height;const ctx=c.getContext('2d',{willReadFrequently:true});
      if(image.data && image.width && image.height) {
        // ordinary unsigned byte RGBA data textures only; float/HDR maps are not color maps
        if(!(image.data instanceof Uint8Array || image.data instanceof Uint8ClampedArray) || image.data.length!==image.width*image.height*4) throw new Error('unsupported data texture format');
        const c2=document.createElement('canvas');c2.width=image.width;c2.height=image.height;
        c2.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(image.data),image.width,image.height),0,0);
        ctx.drawImage(c2,0,0,width,height);
      } else ctx.drawImage(image,0,0,width,height);
      result={key,width,height,pixels:ctx.getImageData(0,0,width,height).data,png:c.toDataURL('image/png'),name:tex.name||image.src||tex.uuid,colorSpace:tex.colorSpace||''};
    } catch(e) {warn('skipped','Unreadable base-color texture: '+(tex.name||key)+' ('+String(e.message)+')');}
    textures.set(key,result);
    return result;
  }
  const srgb = x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4;
  function sampleMap(tex, texData, u,v) {
    if(!texData) return [1,1,1];
    if(tex.matrixAutoUpdate)tex.updateMatrix();
    const m=tex.matrix?.elements;
    if(m) {const a=m[0]*u+m[3]*v+m[6], b=m[1]*u+m[4]*v+m[7];u=a;v=b;}
    const wrap=(a,w)=>w===1000?a-Math.floor(a):w===1002?1-Math.abs(((a%2)+2)%2-1):clamp(a);
    u=wrap(u,tex.wrapS);v=wrap(v,tex.wrapT);
    if(tex.flipY)v=1-v;
    const p=(Math.min(texData.height-1,Math.floor(v*texData.height))*texData.width+Math.min(texData.width-1,Math.floor(u*texData.width)))*4;
    return [0,1,2].map(i=>texData.colorSpace==='srgb'?srgb(texData.pixels[p+i]/255):texData.pixels[p+i]/255);
  }
  function attr3(a,i) {return [a.getX(i),a.getY(i),a.getZ(i)];}
  function buildMeshes(o, matrix, transform, output, rendererCamera, instance, instanceColor) {
    const g=o.geometry, pos=g?.attributes?.position;
    if(!pos || pos.count<3) {warn('skipped','Mesh missing position buffer: '+o.name);return;}
    // Mesh.getVertexPosition() includes morph influence and, for SkinnedMesh, bone deformation.
    const deformed=!!o.isSkinnedMesh || !!o.morphTargetInfluences?.some(w=>w!==0);
    if(o.isSkinnedMesh) {o.skeleton?.update();exact.add('Skinned mesh deformation sampled at every captured frame');warn('approximate','Skinned mesh bone matrices and morph weights are preserved as baked pose metadata; editable rig not reconstructed');}
    if(o.morphTargetInfluences?.length) {exact.add('Morph weights and evaluated vertex positions sampled per frame');warn('approximate','Morph targets baked to evaluated mesh samples rather than editable channels');}
    const target=o.position.clone(), points=[], normals=[], uv=[], attrN=g.attributes.normal, attrUv=g.attributes.uv;
    const baked=transform.shear;
    if(baked)warn('approximate','Non-TRS/sheared world matrix baked into geometry');
    for(let i=0;i<pos.count;i++){
      if(deformed && o.getVertexPosition)o.getVertexPosition(i,target);else target.set(...attr3(pos,i));
      if(baked)target.applyMatrix4(matrix);
      points.push(clean(C(target)));
      if(attrN && !deformed && !baked){const n=target.set(...attr3(attrN,i));normals.push(clean(C(n)));}
      if(attrUv)uv.push(clean([attrUv.getX(i),attrUv.getY(i)]));
    }
    const index=g.index, count=index?.count||pos.count, drawStart=g.drawRange?.start||0;
    const drawEnd=Math.min(count,drawStart+(Number.isFinite(g.drawRange?.count)?g.drawRange.count:count));
    const groups=Array.isArray(o.material)?g.groups:[{start:0,count,materialIndex:0}];
    if(!groups.length){warn('skipped','Multi-material mesh with no draw groups: '+o.name);return;}
    const id=o.uuid+(instance===null?'':':instance'+instance);
    for(let gi=0;gi<groups.length;gi++){
      const grp=groups[gi], m=Array.isArray(o.material)?o.material[grp.materialIndex]:o.material;
      if(!m || !m.visible)continue;
      const bm=baseMaterial(m), td=textureData(m.map), ca=m.vertexColors?g.attributes.color:null;
      if(m.map&&td)warn('approximate','Base-color texture: preserved thumbnail and UV-sampled per-triangle color palette (not full-resolution native texture)');
      if(ca)warn('approximate','Vertex colors baked to per-triangle palette');
      if(instanceColor)warn('approximate','InstancedMesh colors multiply the base color');
      const bins=new Map(), start=Math.max(drawStart,grp.start),end=Math.min(drawEnd,grp.start+grp.count);
      for(let k=start;k+2<end;k+=3){
        let tri=[k,k+1,k+2].map(i=>index?index.getX(i):i);
        if(tri.some(i=>i>=points.length))continue;
        if(baked&&matrix.determinant()<0)[tri[1],tri[2]]=[tri[2],tri[1]];
        let base=[1,1,1];
        if(td&&attrUv){
          let u=0,v=0;for(const i of tri){u+=attrUv.getX(i)/3;v+=attrUv.getY(i)/3;}
          base=sampleMap(m.map,td,u,v);
        }
        if(ca){base=base.map((v,c)=>v*tri.reduce((sum,i)=>sum+attr3(ca,i)[c]/3,0));}
        if(instanceColor)base=base.map((v,c)=>v*instanceColor[c]);
        const palette=(td||ca)?base.map(x=>Math.round(clamp(x)*7)/7):base;
        const key=palette.join(',');
        if(!bins.has(key))bins.set(key,{palette,indices:[]});
        bins.get(key).indices.push(tri);
      }
      let bi=0;
      for(const {palette,indices} of bins.values()){
        if(!indices.length)continue;
        const mid=id+':g'+gi+':p'+bi++, material={...bm,base_color:clean(bm.base_color.map((x,i)=>x*palette[i])),emission:clean(bm.emission.map((x,i)=>m.isMeshBasicMaterial?x*palette[i]:x))};
        // Compact geometry for material groups and palette bins. For flat-shaded
        // materials duplicate triangle corners so recomputed normals remain flat.
        let pts=[], ns=[], us=[], ts=[], lookup=new Map();
        for(const t of indices){
          const tt=t.map(i=>{
            if(!m.flatShading&&lookup.has(i))return lookup.get(i);
            const j=pts.length;lookup.set(i,j);pts.push(points[i]);if(normals.length&&!m.flatShading)ns.push(normals[i]);if(uv.length)us.push(uv[i]);return j;
          });ts.push(tt);
        }
        output.meshes[mid]={positions:pts,normals:ns,uvs:us,indices:ts,smooth_angle_deg:m.flatShading?0:180};
        output.materials[mid]=material;
        output.objects[mid]={id:mid,mesh_id:mid,material_id:mid,transform:baked?identity():transform.transform,visible:true,collection:'Three.js',tags:[o.name||o.type]};
        if(td)output.textureRefs[mid]={key:td.key,baseColor:bm.base_color,emission:bm.emission,basic:!!m.isMeshBasicMaterial,matrix:m.map.matrix.elements.slice(),flipY:m.map.flipY,wrapS:m.map.wrapS,wrapT:m.map.wrapT};
      }
    }
    if(deformed || o.morphTargetInfluences?.length || o.isSkinnedMesh) {
      output.deformation[id]={morphWeights:o.morphTargetInfluences?Array.from(o.morphTargetInfluences):[],boneMatrices:o.skeleton?.boneMatrices?Array.from(o.skeleton.boneMatrices):[],boneNames:o.skeleton?.bones?.map(b=>b.name)||[]};
    }
  }
  function captureScene(r,s,c) {
    s.updateMatrixWorld(true);c.updateMatrixWorld(true);
    const frame={objects:{},meshes:{},materials:{},lights:[],cameras:[],textureRefs:{},deformation:{},environment:null,render:{},source:[],score:0};
    let ambient=[0,0,0];
    s.traverseVisible(o=>{
      if(o.isMesh) {
        if(o.layers && c.layers && !o.layers.test(c.layers))return;
        if(o.isInstancedMesh){
          const mat=o.matrixWorld.clone(), m=o.matrixWorld.clone(), ci=o.instanceColor;
          for(let i=0;i<o.count;i++){o.getMatrixAt(i,mat);m.multiplyMatrices(o.matrixWorld,mat);buildMeshes(o,m,trs(m,o),frame,c,i,ci?attr3(ci,i):null);}
          exact.add('InstancedMesh transforms and instance count sampled');
        } else buildMeshes(o,o.matrixWorld,trs(o.matrixWorld,o),frame,c,null,null);
        exact.add('Visible indexed/non-indexed BufferGeometry, UVs and material groups');
      } else if(o.isLine || o.isPoints || o.isSprite) warn('skipped',o.type+': raster primitive has no triangle mesh mapping');
      if(o.isLight) {
        const intensity=Math.max(0,finite(o.intensity,1)), color=col(o.color), p=o.getWorldPosition(o.position.clone());
        if(o.isAmbientLight||o.isHemisphereLight){ambient=ambient.map((x,i)=>x+color[i]*intensity);if(o.isHemisphereLight)warn('approximate','HemisphereLight reduced to uniform ambient environment');return;}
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
    const bg=s.background?.isColor?col(s.background):[.03,.03,.03];
    const strength=Math.max(...ambient, .02);
    const amb=ambient.map(x=>x/strength);
    // Existing IR uses one environment for both world lighting and the visible
    // background. Preserve the background; ambient energy is approximate.
    frame.environment={preset:s.environment?'studio_softbox':'solid',strength:s.environment?finite(s.environmentIntensity,1):(s.background?.isColor?1:Math.max(.02,strength)),bg_color:clean(s.background?.isColor?bg:amb),hdri_path:null};
    if(s.environment)warn('approximate','Environment/PMREM texture or RoomEnvironment replaced by studio environment; HDR orientation and lighting are not exact');
    if(s.background?.isTexture)warn('skipped','Textured scene background');
    if(s.fog)warn('approximate','Raster fog is not the same as homogeneous path-traced scattering');
    if(ambient.some(x=>x>0)&&s.background?.isColor)warn('approximate','Ambient illumination shares the IR world background color');
    const tone=r.toneMapping, outputColorSpace=r.outputColorSpace;
    const look=tone===0?'standard':tone===6?'agx':'agx'; // AgX is the nearest existing filmic option.
    if(tone!==0&&tone!==6)warn('approximate','Tone mapping '+tone+' mapped to AgX (ACES/Neutral/Reinhard curves are not identical)');
    if(outputColorSpace!=='srgb')warn('approximate','Output color space '+outputColorSpace+' mapped to sRGB');
    frame.render={width:r.domElement.width,height:r.domElement.height,look,exposure:Math.log2(Math.max(.0001,finite(r.toneMappingExposure,1))),toneMapping:tone,outputColorSpace};
    frame.score=Object.values(frame.meshes).reduce((n,m)=>n+m.indices.length,0);
    return frame;
  }
  globalThis.__NB_CAPTURE_RENDER=(r,s,c)=>{
    if(!r?.isWebGLRenderer||!c?.isCamera||!s?.traverseVisible)return;
    calls++;
    if(!armed)return;
    if(r.getRenderTarget?.())warn('approximate','Offscreen render target / EffectComposer postprocessing is not reproduced by the native path tracer');
    try {
      const snap=captureScene(r,s,c);
      if(snap && (!best || snap.score>best.score)){best=snap;canvas=r.domElement;}
      // More than one non-trivial render in a step is a rendering/composer approximation.
      if(snap && best && snap!==best && snap.score>0)warn('approximate','Multiple scene renders in one frame: largest visible triangle scene selected');
    } catch(e) {warn('skipped','Renderer snapshot error: '+String(e.message||e));}
  };
  globalThis.__NB_STATE=()=>({calls,pending:queue.size,hasSnapshot:!!best||!!last,warnings:[...warnMap.values()]});
  globalThis.__NB_STEP=async frame=>{
    clock=frame*1000/fps;
    armed=true;
    const prior=best||last;best=null;
    const fns=[...queue.values()];queue.clear();
    for(const fn of fns){try{fn(clock);}catch(e){warn('skipped','RAF exception: '+String(e.message||e));}}
    await Promise.resolve();
    const snap=best||prior;
    last=snap;
    armed=false;
    const rect=canvas?.getBoundingClientRect();
    const overlays=[...document.querySelectorAll('canvas,svg,aside,div')].filter(e=>e!==canvas&&(e.tagName==='CANVAS'||e.tagName==='SVG'||e.textContent?.trim()&&getComputedStyle(e).position==='absolute')).length;
    if(overlays>0)warn('skipped','DOM/CSS overlays or auxiliary canvases not part of the captured mesh scene');
    return {snapshot:snap,rect:rect?{x:rect.x,y:rect.y,width:rect.width,height:rect.height}:null,
      exact:[...exact],warnings:[...warnMap.values()],calls,pending:queue.size,
      textures:[...textures.values()].filter(Boolean).map(({pixels,...t})=>t)};
  };
}
