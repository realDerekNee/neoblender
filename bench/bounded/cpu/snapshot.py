"""Extract the actual program packer and shader generator from an R20 replay.
The private example built here never creates a device or submits a command.
"""
from pathlib import Path
import sys


def snapshot(root):
    p = Path(root)/"crates/neoblender-render/src/huge/instanced.rs"
    source = p.read_text()
    assert "fn render_inner" in source and "pub fn snapshot" not in source
    s = source[source.index("fn render_inner"):]
    def part(start, stop):
        a = s.index(start)
        b = s.index(stop, a)
        return s[a:b]
    code = """
pub fn snapshot(dir: &Path, spp: u32) -> Result<()> {
    let staged = false;
    let mut shading = crate::metal_pt::shading_tables();
    let layer_offset = shading.len();
    moments::append(&mut shading);
"""
    code += part("    let mut spec: Spec", "    let delta =")
    code += part("    const STEPS: usize", "    if profile &&")
    code += part("    let debug = if profile", "    let with_guides")
    code += """
    let with_guides = true;
    let noisy_guides = true;
"""
    code += part('    let debug = format!("{debug}#define NB_CAMERA_GUIDES', "    let predicted =")
    code += part('    let mut meta = vec![];', '    if index.is_empty()')
    code += part('    let net: Vec<u32>', '    // Independent inverse-CDF')
    code += part('    let mut lights = std::mem::take', '    let lamps =')
    code += part('    let mut camera = spec.camera.to_vec()', '    let mut cam =')
    code += """
    let mut lamps = Vec::new();
    for (i,l) in lights.iter().enumerate() {
        lamps.extend_from_slice(l);
        if ranged { lamps.push(spec.lamp_ranges[i]); }
    }
    if c.points != 0 || spec.border.is_some() || !plan.wave || plan.group != 2 || noise_target.is_none()
        || spec.pixel_filter != footprint::Filter::BlackmanHarris {return Err("unsupported replay".into());}
    std::fs::write(dir.join("trace.metal"), &plan.source).map_err(|e| e.to_string())?;
    fn dump<T>(dir:&Path, name:&str, rows:&[T]) -> Result<()> {
        use std::io::Write;
        let target = dir.join(name);
        // All call sites pass tightly packed arrays of u32 or f32.
        let raw = unsafe { std::slice::from_raw_parts(rows.as_ptr().cast::<u8>(), std::mem::size_of_val(rows)) };
        let mut f = File::create(target).map_err(|e| e.to_string())?;
        f.write_all(raw).map_err(|e| e.to_string())
    }
    dump(dir,"meta",&meta)?;
    dump(dir,"lamps",&lamps)?;
    dump(dir,"tables",&shading)?;
    dump(dir,"net",&net)?;
    dump(dir,"camera",&camera)?;
    dump(dir,"filter",&spec.pixel_filter.inverse())?;
    let bytes = (code.len() + atlas.stream_rows()) * 16;
    let mut buf = vec![0u8; bytes];
    let (instructions, textures) = buf.split_at_mut(code.len()*16);
"""
    code += part('    let (copied, loaded) = rayon::join(', '    let texture_ms =')
    code += """
    dump(dir,"programs",&buf)?;
    println!("camera {}x{} assets {} placements {} lights {} programs {} bytes",
        w,h,meta.len(),c.placements,nlights,bytes);
    Ok(())
}
"""
    p.write_text(source + code)
    (p.parents[2]/'examples/instanced.rs').write_text("""
fn main(){
    let dir=std::env::args_os().nth(1).unwrap();
    neoblender_render::huge::instanced::snapshot(std::path::Path::new(&dir),48).unwrap();
}
""")


if __name__ == "__main__":
    snapshot(sys.argv[1])
