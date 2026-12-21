"""Prepare the 79a4157b library separation as a reviewable patch in the isolated index."""
from r1common import *
import subprocess as sp,textwrap
space(1000)
def git(*a,**kw):return sp.check_output(['git',*a],**kw)
assert git('branch','--show-current').strip()==b'explore/renderer-integrated'
original='79a4157bebd7290c5c049b7f1ebcbc71731b3a5c'
parent=l.read(r/'builds/speedFc.json')['tree']
assert git('rev-parse',original+'^{tree}').decode().strip()==parent
prefix='crates/neoblender-render/src/metal_pt.'
host,shader=prefix+'rs',prefix+'metal'
def src(path):return git('show',parent+':'+path).decode()
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def bracket(s,begin,end):
    i=s.index(begin)
    j=s.index(end,i)
    return s[:i]+'#if NB_STILL_EXTRAS\n'+s[i:j]+'#endif\n'+s[j:]
m=src(shader)
m=bracket(m,'// Only the ordinary still wavefront','\n// Keep scalar alignment')
m=replace(m,'#if NB_STILL_EXTRAS\n// Only the ordinary','''#ifndef NB_STILL_EXTRAS
#define NB_STILL_EXTRAS 0
#endif
#if NB_STILL_EXTRAS
// Only the ordinary''')
m=replace(m,'    return WF_DIRECTIONAL || c.directional;', '''#if NB_STILL_EXTRAS
    return WF_DIRECTIONAL || c.directional;
#else
    return c.directional;
#endif''')
m=replace(m,'    directional = WF_DIRECTIONAL || directional;', '''#if NB_STILL_EXTRAS
    directional = WF_DIRECTIONAL || directional;
#endif''')
m=replace(m,'// Fixed slots share exactly','''#if NB_FIXED_REF || NB_STILL_EXTRAS
// Fixed slots share exactly''')
m=replace(m,'#endif\n\ninline void add_lobe(', '#endif\n#endif\n\ninline void add_lobe(')
m=bracket(m,'    if (WF_DIRECTIONAL && FC_FIXED_LOBES', '#if NB_FIXED_REF')
i=m.index('                // Two agreeing halves can still miss')
j=m.index('\n',m.index('outs[pid].L.w = 2.f;',i))+1
m=m[:i]+'#if NB_STILL_EXTRAS\n'+m[i:j]+'#endif\n'+m[j:]
s=src(host)
s=replace(s,'    lib: Retained<ProtocolObject<dyn MTLLibrary>>,','''    lib: Retained<ProtocolObject<dyn MTLLibrary>>,
    // Keep optional still paths out of generic shader IR. Capture the same scene
    // definitions and math mode even if the optional library is built much later.
    source: ShaderSource,
    still_lib: OnceLock<Result<Retained<ProtocolObject<dyn MTLLibrary>>, String>>,''')
i=s.index('            fc.setConstantValue_type_atIndex(NonNull::from(&shade.directional)')
j=s.index('        }\n        let func = self\n            .lib',i)
s=s[:i]+'''            if shade.directional || shade.emitters {
'''+textwrap.indent(s[i:j],'    ')+'''            }
        }
        let lib = if shade.directional || shade.emitters {
            self.still_lib
                .get_or_init(|| self.source.compile(&self.dev, true))
                .as_ref()
                .map_err(Clone::clone)?
        } else {
            &self.lib
        };
        let func = lib
'''+s[s.index('            .newFunctionWithName_constantValues_error',j):]
i=s.index('    let lib = if let Some(lib) = (path_log.is_none()')
j=s.index('    let queue = dev.newCommandQueue()',i)
config=s[s.index('        // A scene',i):s.index('        let compile_time',i)]
config=replace(config,'{pinned}{SRC}','{pinned}').replace('path_log.is_some()', 'log_paths').replace('stage.as_str()', 'stage')
s=s[:i]+'''    let source = ShaderSource::capture(path_log.is_some(), stage.as_deref())?;
    let lib = if let Some(lib) = (path_log.is_none() && stage.is_none()).then(|| load_precompiled_library(&dev)).flatten() {
        lib
    } else {
        source.compile(&dev, false)?
    };
'''+s[j:]
helper='''struct ShaderSource {
    prefix: String,
    safe_math: bool,
}

impl ShaderSource {
    fn capture(log_paths: bool, stage: Option<&str>) -> Result<Self, String> {
'''+config+'''        Ok(Self {
            prefix: src,
            safe_math: neoblender_ir::envvar::var_os("METAL_SAFE_MATH").is_some(),
        })
    }

    fn compile(
        &self,
        dev: &ProtocolObject<dyn MTLDevice>,
        extras: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLLibrary>>, String> {
        let opts = MTLCompileOptions::new();
        opts.setMathMode(if self.safe_math { MTLMathMode::Safe } else { MTLMathMode::Fast });
        let features = if extras { "#define NB_STILL_EXTRAS 1\\n" } else { "" };
        let src = format!("{}{features}{SRC}", self.prefix);
        let compile_time = std::time::Instant::now();
        let lib = dev
            .newLibraryWithSource_options_error(&NSString::from_str(&src), Some(&opts))
            .map_err(|e| format!("Metal compile failed: {}", e.localizedDescription()))?;
        if neoblender_ir::envvar::var_os("DEBUG").is_some() {
            eprintln!("hb: metal library {:.2} ms extras={extras}", compile_time.elapsed().as_secs_f64() * 1e3);
        }
        Ok(lib)
    }
}

'''
s=replace(s,'fn init() -> Result<Gpu, String> {',helper+'fn init() -> Result<Gpu, String> {')
s=replace(s,'        lib,\n        // Three prepared','        lib,\n        source,\n        still_lib: OnceLock::new(),\n        // Three prepared')
s=replace(s,'            let off = lookup(false);','''            let loaded = g.still_lib.get().is_some();
            let off = lookup(false);
            assert_eq!(g.still_lib.get().is_some(), loaded || directional);''')
s=replace(s,'            let on = lookup(true);','''            let on = lookup(true);
            assert!(matches!(g.still_lib.get(), Some(Ok(_))));''')
# Supply the same pre-captured options to both libraries. No scene name or sample test.
env=dict(os.environ,GIT_INDEX_FILE=str(ram/'isolateLib.index'))
git('read-tree',parent,env=env)
for name,text in [(host,s),(shader,m)]:
    h=git('hash-object','-w','--stdin',input=text.encode()).decode().strip()
    git('update-index','--add','--cacheinfo','100644,'+h+','+name,env=env)
tree=git('write-tree',env=env).decode().strip()
patch=git('diff','--binary',parent,tree)
assert git('diff','--name-only',parent,tree).decode().splitlines()==[shader,host]
git('diff','--check',parent,tree)
(r/'lazy-still.patch').write_bytes(patch)
l.write(dict(parent=parent,tree=tree,hash=l.digest(r/'lazy-still.patch'),source=original),r/'lazy-tree.json')
print(tree,len(patch))
