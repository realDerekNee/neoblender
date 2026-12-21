"""Generate the 12 analytic cases from volume R12. Isolated trees, never the measured renderer."""
import sys,os,math,subprocess as sp,hashlib,difflib
from pathlib import Path
D=Path(__file__).resolve().parent
rev=(D.parent/'freeze.txt').read_text().strip()
assert rev==sp.check_output(['git','rev-parse','730e21b4'],text=True).strip()
w=Path('.integrate/rr15')
inputs=w/'sheets'
inputs.mkdir(exist_ok=True)
for name,half in [('mirror',.65),('receiver',2)]:
    (inputs/(name+'.obj')).write_text(''.join(f'v {i*half} {j*half} 0\n' for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)])+'f 1 2 3\nf 1 3 4\n')
for mirror in (0,1):
    for a in (.125,.5,1.):
        lines=['env("dark_studio",strength=0)']
        if mirror:lines.append('m=load("'+str((inputs/'mirror.obj').resolve())+'") | rot(0,45,0) | mat("gold",color=#ffffff,roughness=0.001)')
        lines.append('s=load("'+str((inputs/'receiver.obj').resolve())+f'") | rot(0,-90,0) | move(3,0,0) | mat("plastic",color=#ffffff,roughness=0.5,ior=1,alpha={a})')
        position='(0,-0.01,4)' if mirror else '(-2,0,0)'
        lines.append(f'cam("hero",pos={position},target=(0,0,0),lens=240)')
        lines.append(f'light_sun("sun",dir=(1,0,-0.5),angle=0,energy={3*math.pi*math.sqrt(1.25)},color=#ffffff)')
        (inputs/f'{mirror}-{a}.nb').write_text('\n'.join(lines)+'\n')
for label in ['before','after']:
    tree=w/f'sheet-{label}'
    tree.mkdir(exist_ok=False)
    contents=sp.check_output(['git','archive',rev,'Cargo.lock','Cargo.toml','crates'])
    sp.run(['tar','-x','-C',tree],input=contents,check=True)
    if label=='after':sp.run(['git','apply','--directory='+str(tree),str(D/'native-coverage.patch')],check=True)
    crate=tree/'crates/neoblender-render'
    # Identify the route in both builds. This print is never present in the benchmark suite.
    p=crate/'src/metal_pt.rs'
    text=p.read_text()
    line='\n    let mut _wf_guard_hold = None;'
    assert text.count(line)==1
    p.write_text(text.replace(line,'\n    eprintln!("R15_SHEET wave={use_wf}");\n'+line))
    (crate/'examples/sheet.rs').write_bytes((D/'sheet.rs').read_bytes())
p=w/'sheet-after/crates/neoblender-render/src'
for file in ['metal_pt.rs','metal_pt.metal','pathtracer.rs','pathtracer/transport.rs']:
    print(file,hashlib.sha256((p/file).read_bytes()).hexdigest())
