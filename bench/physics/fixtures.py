"""Scene descriptions shared by Blender and Neo. Positions in declared scene units."""
import math, json
from pathlib import Path

def mat(rho=1,**kw):
    m=dict(base_color=[rho]*3 if isinstance(rho,(int,float)) else rho,
           metallic=0,roughness=.5,transmission=0,ior=1.,alpha=1.,clearcoat=0.)
    m.update(kw)
    return m

def quad(v,m):
    return dict(vertices=v,faces=[[0,1,2],[0,2,3]],material=m)
def plane(z,m,x0=-8,x1=8,y0=-8,y1=8):
    return quad([[x0,y0,z],[x1,y0,z],[x1,y1,z],[x0,y1,z]],m)
def block(x,y,z,X,Y,Z,m):
    vs=[[a,b,h] for h in (z,Z) for a,b in [(x,y),(X,y),(X,Y),(x,Y)]]
    quads=[[3,2,1,0],[4,5,6,7]]+[[i,(i+1)%4,(i+1)%4+4,i+4] for i in range(4)]
    return dict(vertices=vs,faces=[t for a,b,c,d in quads for t in ([a,b,c],[a,c,d])],material=m)

def lamp(x,y,z,s,p):
    return dict(id='L',kind=dict(type='area',position=[x,y,z],target=[x,y,z-1],size=[s,s]),color=[1]*3,energy=p)
def scene(objects,lights=(),env=0,w=24,h=24,spp=128,lens=80,eye=(0,0,2),aim=(0,0,0),up=(0,1,0)):
    return dict(objects=objects,lights=lights,world=dict(preset='solid',strength=1,bg_color=[env]*3),
                camera=dict(position=eye,target=aim,lens_mm=lens,sensor_width_mm=36,up=up),
                units='meters',w=w,h=h,spp=spp,seed=17431,denoise=False)

def cornell():
    white=mat(.72)
    ob=dict(floor=plane(0,white,-1,1,-1,1),
            roof=plane(2,white,-1,1,-1,1),
            left=quad([[-1,-1,0],[-1,1,0],[-1,1,2],[-1,-1,2]],mat([.68,.055,.04])),
            right=quad([[1,1,0],[1,-1,0],[1,-1,2],[1,1,2]],mat([.055,.50,.095])),
            back=quad([[-1,1,0],[1,1,0],[1,1,2],[-1,1,2]],white),
            tall=block(.09,.06,0,.68,.70,1.29,white),
            low=block(-.76,-.58,0,-.16,.04,.56,white))
    ob['roof']['faces']=[[0,2,1],[0,3,2]]
    return scene(ob,[lamp(0,-.12,1.98,.6,13.5)],w=64,h=64,spp=512,lens=42,eye=(0,-3.45,1),aim=(0,0,1),up=(0,0,1))

def build():
    mats=dict(diffuse=mat(),gray=mat(.18),dielectric=mat(ior=1.5),
              coat=mat(ior=1.5,clearcoat=1,clearcoat_roughness=.35),
              metal=mat(metallic=1,roughness=.85),mirror=mat(metallic=1,roughness=0),
              glass=mat(ior=1.5,transmission=1,roughness=0),roughglass=mat(ior=1.5,transmission=1,roughness=.45),
              matched=mat(transmission=1,roughness=0))
    cases={'cornell':cornell()}
    for k,m in mats.items():
        cases[k]=scene(dict(slab=block(-4,-4,-.2,4,4,0,m)),env=1)
    for e in (1,100):
        cases['clamp'+str(e)]=scene(dict(slab=block(-4,-4,-.2,4,4,0,mats['glass'])),env=e)
    cases['grazing']=scene(dict(p=plane(0,mats['metal'])),env=1,lens=350,eye=(2,0,.35))
    for u,scale in [('meters',1),('millimeters',1000)]:
        for focus in (1,2):
            em=mat(0,emission=[1]*3,emission_strength=1)
            c=scene(dict(p=plane(0,em,0,4*scale,-4*scale,4*scale)),eye=(0,0,2*scale),lens=100,w=128,h=16,spp=128)
            c['camera'].update(dof_fstop=1,dof_focus_dist=focus*scale)
            c['units']=u
            cases[u+str(focus)]=c
    cases['area']=scene(dict(p=plane(0,mat(.8))),[lamp(0,0,2,2,4*math.pi)],lens=36,w=48,h=48)
    for n in (16,17,32,65):
        lights=[]
        for i in range(n):
            a=i*2.399963
            d=.63+(i%7)*.22
            lights.append(dict(id=str(i),kind=dict(type='point',position=[d*math.cos(a),d*math.sin(a),1+(i%3)*.5],radius=0),
                               color=[1,.5,.25] if i%2 else [.25,.5,1],energy=40*(1+i%5)/n))
        cases['di'+str(n)]=scene(dict(p=plane(0,mat(.8))),lights,w=48,h=48,spp=128,lens=30)
    # Mirror-clipped virtual emitter. Physical footprint shifts across the receiver.
    for k,r in [('direct',0),('bounce',1)]:
        ob=dict(p=plane(0,mat(.8),0,5),wall=quad([[0,-6,0],[0,6,0],[0,6,.9],[0,-6,.9]],mat(r,metallic=r,roughness=0)))
        cases[k]=scene(ob,[lamp(1,0,2,.8,math.pi*.64)],w=64,h=32,spp=512,lens=40,eye=(1,0,2),aim=(1,0,0))
    # Camera below a flat glass port, plate wide enough that all direct paths cross both interfaces.
    for rho in (.02,.6):
        cases['port'+str(int(rho*100))]=scene(dict(p=plane(0,mat(rho),-2,2,-2,2),
              port=block(-1.5,-1.5,.65,1.5,1.5,.85,mats['glass'])),[lamp(0,0,2,1.6,math.pi*2.56)],
              w=40,h=40,spp=512,lens=24,eye=(0,0,.50))
    # Known single scattering integral, no emissive surface or environment.
    cases['scatter']=scene(dict(p=plane(0,mat(0))),[dict(id='p',kind=dict(type='point',position=[.7,0,1],radius=0),energy=16*math.pi**2,color=[1]*3)],spp=384,lens=160)
    cases['scatter']['world'].update(fog_color=[.2,.5,1],fog_density=1.)
    # An isolated camera background, with a mesh behind the camera. No illumination to scatter in.
    cases['clearChannel']=scene(dict(p=plane(3,mat(0))),spp=16)
    cases['clearChannel']['world'].update(fog_color=[0,.5,1],fog_density=1.,camera_background=[1,1,1])
    # Analytic vertical exponential layer, black horizon, luminous target.
    cases['beer']=scene(dict(p=plane(0,mat(0,emission=[1]*3,emission_strength=1))),spp=16)
    cases['beer']['world']['haze']=dict(visibility=5,height=1,fog_visibility=0,fog_height=.1)
    return dict(cases=cases,reciprocity={k:m for k,m in mats.items() if k not in ('mirror','glass','matched')})
if __name__=='__main__':
    Path('.audit/inputs.json').write_text(json.dumps(build()))
