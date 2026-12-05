// Original high-end desk speaker product visualization: 8-second turntable.
import * as T from 'three';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setSize(innerWidth,innerHeight);renderer.toneMapping=T.AgXToneMapping;document.body.append(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color(0x586477);const camera=new T.PerspectiveCamera(38,innerWidth/innerHeight,.1,100);camera.position.set(4.7,3.0,6.6);camera.lookAt(0,1.05,0);
const mat=(color,metalness,roughness)=>new T.MeshStandardMaterial({color,metalness,roughness});const shell=mat(0x304655,.68,.28),rim=mat(0xb8c5d2,.82,.22),rubber=mat(0x192124,0,.65),copper=mat(0xdb8c3e,.8,.25),cone=mat(0x49586c,.25,.45),ground=mat(0x7c8390,0,.58);
const led=new T.MeshStandardMaterial({color:0x46bcde,emissive:0x24bcef,emissiveIntensity:.8,roughness:.25});
function add(g,m,p,x,y,z){const o=new T.Mesh(g,m);o.position.set(x,y,z);p.add(o);return o;}
function light(color,intensity,x,y,z){const o=new T.PointLight(color,intensity);o.position.set(x,y,z);scene.add(o);}
light(0xffe7d0,190,3.5,5,3.2);light(0xc9e6ff,160,-4,3,-3);light(0xffffff,90,0,5,-3);scene.add(new T.AmbientLight(0xffffff,.5));
const f=add(new T.PlaneGeometry(40,40),ground,scene,0,-.08,0);f.rotation.x=-Math.PI/2;
add(new T.CylinderGeometry(1.7,1.82,.18,80),rim,scene,0,.01,0);
const p=new T.Group();p.position.y=.13;scene.add(p);
add(new RoundedBoxGeometry(1.8,2.1,1.15,3,.14),shell,p,0,1.05,0);
add(new RoundedBoxGeometry(1.5,1.86,.08,3,.115),rubber,p,0,1.06,.585);
function disk(radius,depth,m,y,z){const x=add(new T.CylinderGeometry(radius,radius,depth,64),m,p,0,y,z);x.rotation.x=Math.PI/2;return x;}
function ring(radius,tube,m,y,z){return add(new T.TorusGeometry(radius,tube,12,64),m,p,0,y,z);}
for(const [y,r] of [[.7,.49],[1.57,.28]]){disk(r+.035,.07,rim,y,.65);ring(r,.026,copper,y,.705);disk(r-.04,.07,cone,y,.68);ring(r*.74,.025,rubber,y,.728);disk(r*.36,.05,rubber,y,.742);}
const knob=add(new T.CylinderGeometry(.15,.15,.07,40),copper,p,0,2.13,.0);add(new RoundedBoxGeometry(.55,.075,.04,2,.02),led,p,0,1.98,.641);
for(let i=0;i<7;i++){add(new RoundedBoxGeometry(.045,.78,.05,1,.015),rubber,p,-.42+i*.14,1.06,-.59);}
function frame(ms){const t=ms/1000;p.rotation.y=(t/8)*2*Math.PI+.48;renderer.render(scene,camera);requestAnimationFrame(frame)}requestAnimationFrame(frame);
