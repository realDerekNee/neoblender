// Original architectural visualization and deterministic camera flythrough.
import * as T from 'three';
const renderer=new T.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});renderer.setSize(innerWidth,innerHeight);renderer.toneMapping=T.AgXToneMapping;document.body.append(renderer.domElement);
const scene=new T.Scene();scene.background=new T.Color(0x273642);const cam=new T.PerspectiveCamera(66,innerWidth/innerHeight,.05,120);
const concrete=new T.MeshStandardMaterial({color:0x9e9b90,roughness:.68}),floor=new T.MeshStandardMaterial({color:0x495b63,metalness:.15,roughness:.25}),brass=new T.MeshStandardMaterial({color:0xb98649,metalness:.72,roughness:.26}),dark=new T.MeshStandardMaterial({color:0x182b36,roughness:.4});
const glow=new T.MeshStandardMaterial({color:0xf9e8c7,emissive:0xffe4bb,emissiveIntensity:2.2,roughness:.2});
function box(x,y,z,w,h,d,mat){const o=new T.Mesh(new T.BoxGeometry(w,h,d),mat);o.position.set(x,y,z);scene.add(o);return o;}
box(0,-.12,-15,9,.24,46,floor);box(-4.4,2.1,-15,.3,4.2,46,concrete);box(4.4,2.1,-15,.3,4.2,46,concrete);box(0,4.3,-15,9,.3,46,concrete);
for(let i=0;i<12;i++){
 const z=2-i*3.2;
 box(-3.85,2.0,z,.5,4,.44,brass);box(3.85,2,z,.5,4,.44,brass);box(0,3.9,z,8.2,.34,.44,brass);
 box(0,3.65,z,7.1,.08,.12,glow);box(-3.53,1.95,z,.055,3.25,.10,glow);box(3.53,1.95,z,.055,3.25,.10,glow);
 const pt=new T.PointLight(0xffdda8,26);pt.position.set(0,3.3,z);scene.add(pt);
 if(i%2===1){for(const sign of [-1,1]){const plinth=box(sign*2.8,.42,z-1.5,.8,.84,.84,dark);const art=new T.Mesh(new T.TorusKnotGeometry(.43,.13,48,10,2,3),sign<0?brass:concrete);art.position.set(sign*2.8,1.35,z-1.5);art.rotation.set(.15,i*.45,sign*.25);scene.add(art);}}
}
box(0,2.0,-36,8.2,4,.4,dark);scene.add(new T.AmbientLight(0xffffff,.32));
function frame(ms){const t=ms/1000;cam.position.set(.37*Math.sin(t*.85),1.65+.12*Math.sin(t*.8),4-3.5*t);cam.lookAt(.25*Math.sin(t*.7+1),1.9,cam.position.z-5.2);renderer.render(scene,cam);requestAnimationFrame(frame)}requestAnimationFrame(frame);
