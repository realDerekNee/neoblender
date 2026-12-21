from edit18 import *
def limits(s):
    line='    let split = std::env::var_os("NB_INSTANCED_TIMESTAMPS").is_some();\n'
    s=rep(s,line,'')
    s=rep(s,'    let rows = if wave {',line+'    let rows = if wave {')
    return rep(s,'    report["wave_bands"] = json!(bands);','    report["wave_bands"] = json!(bands);\n    report["deferred"] = json!(deferred);')
edit('unified','candidate',{'crates/neoblender-render/src/huge/instanced.rs':limits})
