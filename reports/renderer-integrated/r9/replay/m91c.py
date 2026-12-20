from h9 import *
p=Path('crates/neoblender-render/src/metal_pt.rs')
resolve([p],{'metal_pt.rs':[lambda a,b:b[:b.index('    let early')]+a,lambda a,b:a.replace('|| first.is_some_and','|| (neighbor && done == 1) || first.is_some_and'),'a','a','b']},None)
