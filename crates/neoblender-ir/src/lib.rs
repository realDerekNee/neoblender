//! Shared intermediate representation (`neoblender-ir`) for NeoBlender scenes.
//!
//! Defines double-precision geometry (`TriMesh`), PBR and procedural materials (`Material`,
//! `ProceduralTex`), lights, cameras, environments (including homogeneous world volumetrics),
//! rigs/bones, keyframe animation tracks (`AnimTrack`, `Easing`, `Extrapolation`), object and
//! rig constraints (`Constraint`), structural diffing, deterministic scene lint records, export-check /
//! measurement reports, declared expectations (`expect(...)`) with their report, and the sun position / physical
//! sky model ([`sky`]).

pub mod anim;
pub mod boundary;
pub mod check;
pub mod diff;
pub mod envvar;
pub mod expect;
mod hierarchy;
pub mod images;
pub mod lint;
pub mod math;
pub mod mesh;
mod pose;
pub mod scene;
pub mod sky;
pub mod smoothing;
mod topology;

pub use anim::*;
pub use boundary::*;
pub use check::*;
pub use diff::*;
pub use expect::*;
pub use images::*;
pub use lint::*;
pub use math::*;
pub use mesh::*;
pub use pose::MeshPose;
pub use scene::*;
