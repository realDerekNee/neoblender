// Original procedural kinetic sculpture driven entirely by requestAnimationFrame.
import * as T from 'three';
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
renderer.setSize(innerWidth,innerHeight);renderer.toneMapping=T.AgXToneMapping;document.body.append(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color(0x313d51);
const camera=new T.PerspectiveCamera(40,innerWidth/innerHeight,.1,100);camera.position.set(5,3.3,6.8);camera.lookAt(0,1.15,0);
const s=(color,metalness,roughness)=>new T.MeshStandardMaterial({color,metalness,roughness});
const gold=s(0xffb866,.8,.26),cyan=s(0x174e7c,.72,.22),ivory=s(0xe6e8ef,.3,.3),graphite=s(0x202b3c,.3,.42);
function mesh(g,m,p,x,y,z){const o=new T.Mesh(g,m);o.position.set(x,y,z);p.add(o);return o;}
function light(color,intensity,x,y,z){const o=new T.PointLight(color,intensity);o.position.set(x,y,z);scene.add(o);}
light(0xffe6ce,180,3,5,3);light(0xb6ddff,150,-4,3,-2);scene.add(new T.AmbientLight(0xffffff,.5));
const ground=mesh(new T.PlaneGeometry(40,40),s(0x465466,.0,.8),scene,0,-.06,0);ground.rotation.x=-Math.PI/2;
mesh(new T.CylinderGeometry(.78,.94,.25,64),graphite,scene,0,.125,0);mesh(new T.CylinderGeometry(.48,.62,.08,64),gold,scene,0,.29,0);
const core=new T.Group();core.position.y=1.4;scene.add(core);mesh(new T.SphereGeometry(.28,32,20),gold,core,0,0,0);
const petals=[];
for(let i=0;i<12;i++){
 const pivot=new T.Group();pivot.rotation.y=i*Math.PI/6;core.add(pivot);
 const arm=new T.Group();pivot.add(arm);const curve=new T.CatmullRomCurve3([new T.Vector3(.24,0,0),new T.Vector3(.66,.32,0),new T.Vector3(1.03,.42,.08),new T.Vector3(1.33,.04,.15)]);
 mesh(new T.TubeGeometry(curve,30,.065,8,false),i%2?ivory:gold,arm,0,0,0);
 const plate=mesh(new T.SphereGeometry(.17,20,12),i%2?cyan:gold,arm,1.33,.04,.15);plate.scale.set(1,.5,.85);petals.push(arm);
}
function frame(ms){const t=ms/1000;core.rotation.y=t*.55;for(let i=0;i<petals.length;i++){petals[i].rotation.z=.36*Math.sin(t*2.4+i*.6);petals[i].rotation.x=.16*Math.cos(t*1.8+i*.4);}renderer.render(scene,camera);requestAnimationFrame(frame)}requestAnimationFrame(frame);
