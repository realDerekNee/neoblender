from h9 import *
r=Path('crates/neoblender-render/src')
replace=lambda a,b:a.replace('MAX_TRANSPARENT-st.n_transp','remaining')
sol={'metal_pt.rs':['ab',lambda a,b:a.replace('624','640'),lambda a,b:'            transparency: [0; 4],\n'+a],'metal_pt.metal':['ab',replace,replace,replace]}
for f in sol:resolve([r/f],sol,None)
