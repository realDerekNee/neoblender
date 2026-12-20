from h9 import *
p=Path('crates/neoblender-render/src/metal_pt.metal')
resolve([p],{p.name:[lambda a,b:a[:a.index('            primary_class')]+b[b.index('            primary_class'):]]},None)
