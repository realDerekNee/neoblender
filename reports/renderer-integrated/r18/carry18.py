from edit18 import *
def borrow(s):
    return rep(s,'if let Some(stage) = stage {\n            let flags = match stage.as_str()', 'if let Some(ref stage) = stage {\n            let flags = match stage.as_str()')
for base,name in [('mixedAO','rawStudio'),('depth','hard')]:
    edit(base,name,{'crates/neoblender-render/src/metal_pt.rs':borrow})
