//! Export exactly the scene used by gpu_bench to the independent Blender compiler.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut session = neoblender_dsl::SceneSession::new();
    let path = std::env::args().nth(1).ok_or("usage: volume_ir FILE.nb")?;
    session.eval_script(&std::fs::read_to_string(path)?, true)?;
    serde_json::to_writer(std::io::stdout().lock(), &session.scene)?;
    Ok(())
}
