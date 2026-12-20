"""Build only the local example. Keep the frozen R8 compiler and camera path in build.sh."""
from pathlib import Path
import subprocess, shutil, sys

src=Path("target/caustics-studio")
rev="8893dc68156e6c241c3f957121efec326c57923e"
# Load the capture schema, not the additional production renderer extensions.
code=subprocess.check_output(["git","show",rev+":crates/neoblender-render/examples/production.rs"],text=True)
code=code[code.index("use neoblender_ir::{"):code.index('#[cfg(not(target_os = "macos"))]')]
# R8 stores volume budgets on CyclesSettings and has no second environment cap.
code=code.replace("scene.environment.volume_bounces = volume as u32;",
                  "assert_eq!(scene.cycles.as_ref().unwrap().volume_bounces,volume as u32);")
path=src/"crates/neoblender-render/examples/nine_defaults.rs"
path.write_text(code+Path(__file__).with_name("nine_defaults.rs").read_text())
target=Path("target/caustics-build")
out=Path("target/caustics")/sys.argv[1]/"nine_defaults"
assert out.parent.is_dir() and not out.exists()
subprocess.run(["cargo","build","--release","--offline","--manifest-path",src/"Cargo.toml","--target-dir",target,
                "-p","neoblender-render","--example","nine_defaults"],check=True)
shutil.copy2(target/"release/examples/nine_defaults",out)
