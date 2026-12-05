//! Shared intermediate representation (`hb-ir`) for HyperBlend scenes.
//!
//! Defines double-precision geometry (`TriMesh`), PBR and procedural materials (`Material`,
//! `ProceduralTex`), lights, cameras, environments (including homogeneous world volumetrics),
//! rigs/bones, keyframe animation tracks (`AnimTrack`, `Easing`, `Extrapolation`), object and
//! rig constraints (`Constraint`), structural diffing, and deterministic scene lint records.

pub mod anim;
pub mod diff;
pub mod lint;
pub mod math;
pub mod mesh;
pub mod scene;

pub use anim::*;
pub use diff::*;
pub use lint::*;
pub use math::*;
pub use mesh::*;
pub use scene::*;
