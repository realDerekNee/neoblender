//! File type from the bytes, never from the server's `Content-Type` or the URL. The caller states a [`Kind`]; the
//! sniffed [`Format`] must fit it. Executables, scripts, installers and HTML pages are refused for every kind.

use super::Refusal;
use std::io::Read;
use std::path::Path;

/// How many leading bytes the type check looks at.
pub(crate) const SNIFF_LEN: usize = 64 * 1024;

/// What the caller expects to download.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// PNG, JPEG, WebP, TIFF, BMP, KTX2, DDS, OpenEXR or Radiance HDR.
    Image,
    /// Same formats as [`Kind::Image`].
    Texture,
    /// OpenEXR or Radiance HDR.
    Hdri,
    /// GLB, glTF JSON, OBJ, STL, PLY, FBX, USD (usda, usdc, usdz) or `.blend` (plain or gzip-compressed).
    Model,
    /// Any data that is not an executable, script, installer or HTML page.
    Other,
}

impl Kind {
    pub fn parse(s: &str) -> Option<Kind> {
        Some(match s.to_ascii_lowercase().as_str() {
            "image" => Kind::Image,
            "texture" => Kind::Texture,
            "hdri" => Kind::Hdri,
            "model" => Kind::Model,
            "other" => Kind::Other,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Kind::Image => "image",
            Kind::Texture => "texture",
            Kind::Hdri => "hdri",
            Kind::Model => "model",
            Kind::Other => "other",
        }
    }

    /// Whether a file of this format may be saved for this kind.
    pub fn fits(self, f: Format) -> bool {
        use Format::*;
        match self {
            Kind::Image | Kind::Texture => matches!(f, Png | Jpeg | Webp | Tiff | Bmp | Ktx2 | Dds | Exr | Hdr),
            Kind::Hdri => matches!(f, Exr | Hdr),
            Kind::Model => matches!(f, Glb | Gltf | Obj | Stl | Ply | Fbx | Usda | Usdc | Usdz | Blend),
            Kind::Other => true,
        }
    }

    fn expects(self) -> &'static str {
        match self {
            Kind::Image | Kind::Texture => "an image (PNG, JPEG, WebP, TIFF, BMP, KTX2, DDS, OpenEXR or Radiance HDR)",
            Kind::Hdri => "an HDRI (OpenEXR or Radiance HDR)",
            Kind::Model => "a model (GLB, glTF, OBJ, STL, PLY, FBX, USD/USDZ or .blend)",
            Kind::Other => "any data file",
        }
    }
}

/// A sniffed file type. The saved file's extension is always [`Format::ext`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
    Webp,
    Tiff,
    Bmp,
    Ktx2,
    Dds,
    Exr,
    Hdr,
    Glb,
    Gltf,
    Obj,
    Stl,
    Ply,
    Fbx,
    Usda,
    Usdc,
    Usdz,
    /// `.blend`, plain or gzip-compressed.
    Blend,
    /// Wavefront material library (an OBJ companion).
    Mtl,
    Json,
    Text,
    Zip,
    Gzip,
    Zstd,
    /// Anything else (no recognised signature).
    Data,
}

impl Format {
    /// File extension (without the dot); also the short name used in JSON.
    pub fn ext(self) -> &'static str {
        use Format::*;
        match self {
            Png => "png",
            Jpeg => "jpg",
            Webp => "webp",
            Tiff => "tif",
            Bmp => "bmp",
            Ktx2 => "ktx2",
            Dds => "dds",
            Exr => "exr",
            Hdr => "hdr",
            Glb => "glb",
            Gltf => "gltf",
            Obj => "obj",
            Stl => "stl",
            Ply => "ply",
            Fbx => "fbx",
            Usda => "usda",
            Usdc => "usdc",
            Usdz => "usdz",
            Blend => "blend",
            Mtl => "mtl",
            Json => "json",
            Text => "txt",
            Zip => "zip",
            Gzip => "gz",
            Zstd => "zst",
            Data => "bin",
        }
    }

    pub fn describe(self) -> &'static str {
        use Format::*;
        match self {
            Png => "PNG image",
            Jpeg => "JPEG image",
            Webp => "WebP image",
            Tiff => "TIFF image",
            Bmp => "BMP image",
            Ktx2 => "KTX2 texture",
            Dds => "DDS texture",
            Exr => "OpenEXR image",
            Hdr => "Radiance HDR image",
            Glb => "binary glTF (GLB)",
            Gltf => "glTF JSON",
            Obj => "Wavefront OBJ",
            Stl => "STL mesh",
            Ply => "PLY mesh",
            Fbx => "FBX model",
            Usda => "USD (text)",
            Usdc => "USD (binary)",
            Usdz => "USDZ package",
            Blend => "Blender .blend",
            Mtl => "Wavefront material library",
            Json => "JSON",
            Text => "plain text",
            Zip => "ZIP archive",
            Gzip => "gzip data",
            Zstd => "zstd data",
            Data => "unrecognised data",
        }
    }
}

/// The result of looking at the leading bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Sniffed {
    Format(Format),
    /// Refused for every kind: executables, scripts, installers, shortcuts, HTML pages.
    Forbidden(&'static str),
}

fn u16le(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

fn u32le(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn strip_bom(b: &[u8]) -> &[u8] {
    b.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(b)
}

fn starts_with_ci(b: &[u8], prefix: &[u8]) -> bool {
    b.len() >= prefix.len() && b[..prefix.len()].eq_ignore_ascii_case(prefix)
}

fn skip_ws(b: &[u8]) -> &[u8] {
    let n = b
        .iter()
        .take_while(|c| matches!(c, b' ' | b'\t' | b'\n' | b'\r' | b'\x0c'))
        .count();
    &b[n..]
}

/// An HTML page (WHATWG sniffing signatures, after a BOM, whitespace, an XML declaration and comments).
fn is_html(head: &[u8]) -> bool {
    let mut b = skip_ws(strip_bom(head));
    for _ in 0..8 {
        let end = if b.starts_with(b"<?xml") {
            b.windows(2).position(|w| w == b"?>").map(|i| i + 2)
        } else if b.starts_with(b"<!--") {
            b.windows(3).position(|w| w == b"-->").map(|i| i + 3)
        } else {
            break;
        };
        match end {
            Some(e) => b = skip_ws(&b[e..]),
            None => return false,
        }
    }
    if starts_with_ci(b, b"<!doctype html") {
        return matches!(b.get(14), None | Some(b' ' | b'\t' | b'\n' | b'\r' | b'>'));
    }
    const TAGS: &[&[u8]] = &[
        b"<html",
        b"<head",
        b"<body",
        b"<script",
        b"<iframe",
        b"<h1",
        b"<div",
        b"<font",
        b"<table",
        b"<a",
        b"<style",
        b"<title",
        b"<b",
        b"<br",
        b"<p",
        b"<meta",
        b"<link",
        b"<noscript",
        b"<form",
    ];
    TAGS.iter().any(|t| {
        starts_with_ci(b, t) && matches!(b.get(t.len()), None | Some(b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/'))
    })
}

fn forbidden(head: &[u8]) -> Option<&'static str> {
    let b = head;
    if b.starts_with(b"\x7fELF") {
        return Some("an ELF executable");
    }
    for m in [
        b"\xfe\xed\xfa\xce",
        b"\xfe\xed\xfa\xcf",
        b"\xce\xfa\xed\xfe",
        b"\xcf\xfa\xed\xfe",
    ] {
        if b.starts_with(m) {
            return Some("a Mach-O executable");
        }
    }
    if b.starts_with(b"\xca\xfe\xba\xbe") || b.starts_with(b"\xca\xfe\xba\xbf") || b.starts_with(b"\xbe\xba\xfe\xca") {
        return Some("a universal (fat) Mach-O executable or Java class file");
    }
    if b.starts_with(b"MZ") {
        return Some("a Windows executable (MZ/PE)");
    }
    if strip_bom(b).starts_with(b"#!") {
        return Some("a script (#!)");
    }
    if b.starts_with(b"\x4c\x00\x00\x00\x01\x14\x02\x00\x00\x00\x00\x00\xc0\x00\x00\x00\x00\x00\x00\x46") {
        return Some("a Windows shortcut (.lnk)");
    }
    if b.starts_with(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1") {
        return Some("a Windows installer or OLE compound file (.msi)");
    }
    if b.starts_with(b"xar!") {
        return Some("a macOS installer package (.pkg)");
    }
    if b.starts_with(b"!<arch>\ndebian-binary") {
        return Some("a Debian package");
    }
    if b.starts_with(b"\xed\xab\xee\xdb") {
        return Some("an RPM package");
    }
    let t = skip_ws(strip_bom(b));
    for (sig, what) in [
        (&b"[internetshortcut]"[..], "a Windows Internet shortcut (.url)"),
        (b"[shell]", "a Windows shell command file (.scf)"),
        (b"[desktop entry]", "a desktop launcher (.desktop)"),
    ] {
        if starts_with_ci(t, sig) {
            return Some(what);
        }
    }
    if is_html(b) {
        return Some("an HTML page (often a sign-in, error or landing page instead of the file)");
    }
    None
}

/// UTF-8 text without NULs or stray control characters. A multi-byte character cut off at the end of an
/// incomplete head is tolerated.
fn is_text(head: &[u8], complete: bool) -> bool {
    let s = match std::str::from_utf8(head) {
        Ok(s) => s,
        Err(e) if !complete && e.error_len().is_none() && head.len() - e.valid_up_to() < 4 => {
            match std::str::from_utf8(&head[..e.valid_up_to()]) {
                Ok(s) => s,
                Err(_) => return false,
            }
        }
        Err(_) => return false,
    };
    s.chars()
        .all(|c| !c.is_control() || matches!(c, '\t' | '\n' | '\r' | '\x0c'))
}

/// Complete lines of a text head (the last line is dropped when the head is cut off).
fn lines(head: &[u8], complete: bool) -> Vec<&str> {
    let text =
        std::str::from_utf8(head).unwrap_or_else(|e| std::str::from_utf8(&head[..e.valid_up_to()]).unwrap_or(""));
    let mut v: Vec<&str> = text.split('\n').collect();
    if !complete && v.len() > 1 {
        v.pop();
    }
    v
}

fn first_word(line: &str) -> &str {
    line.split_whitespace().next().unwrap_or("")
}

fn is_obj(head: &[u8], complete: bool) -> bool {
    const KEYS: &[&str] = &[
        "v",
        "vt",
        "vn",
        "vp",
        "f",
        "l",
        "p",
        "o",
        "g",
        "s",
        "mtllib",
        "usemtl",
        "cstype",
        "deg",
        "bmat",
        "step",
        "curv",
        "curv2",
        "surf",
        "parm",
        "trim",
        "hole",
        "scrv",
        "sp",
        "end",
        "con",
        "mg",
        "lod",
        "usemap",
        "maplib",
        "shadow_obj",
        "trace_obj",
        "ctech",
        "stech",
        "bevel",
        "c_interp",
        "d_interp",
        "call",
        "csh",
    ];
    let mut statements = 0;
    let mut continued = false;
    for line in lines(head, complete) {
        let l = line.trim();
        let was_continued = continued;
        continued = l.ends_with('\\');
        if was_continued || l.is_empty() || l.starts_with('#') {
            continue;
        }
        if !KEYS.contains(&first_word(l)) {
            return false;
        }
        statements += 1;
    }
    statements > 0
}

fn is_mtl(head: &[u8], complete: bool) -> bool {
    let mut saw_newmtl = false;
    for line in lines(head, complete) {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let w = first_word(l);
        if w == "newmtl" {
            saw_newmtl = true;
            continue;
        }
        let known = matches!(
            w,
            "Ka" | "Kd"
                | "Ks"
                | "Ke"
                | "Ns"
                | "Ni"
                | "d"
                | "Tr"
                | "Tf"
                | "illum"
                | "sharpness"
                | "bump"
                | "disp"
                | "decal"
                | "refl"
                | "norm"
                | "Pr"
                | "Pm"
                | "Ps"
                | "Pc"
                | "Pcr"
                | "aniso"
                | "anisor"
        ) || w.starts_with("map_");
        if !saw_newmtl || !known {
            return false;
        }
    }
    saw_newmtl
}

fn usdz_first_entry(head: &[u8]) -> bool {
    let (Some(n), Some(_)) = (u16le(head, 26), u16le(head, 28)) else {
        return false;
    };
    let Some(name) = head.get(30..30 + n as usize) else {
        return false;
    };
    let name = String::from_utf8_lossy(name).to_ascii_lowercase();
    name.ends_with(".usda") || name.ends_with(".usdc") || name.ends_with(".usd")
}

/// A gzip stream whose decompressed start is a `.blend` header (how Blender and Poly Haven compress them).
fn gzip_blend(head: &[u8]) -> bool {
    let mut d = flate2::read::GzDecoder::new(head);
    let mut out = [0u8; 7];
    let mut got = 0;
    while got < out.len() {
        match d.read(&mut out[got..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => got += n,
        }
    }
    got == out.len() && &out == b"BLENDER"
}

/// Whether a binary STL of `total` bytes is consistent with its triangle count.
fn binary_stl_len(head: &[u8]) -> Option<u64> {
    Some(84 + 50 * u32le(head, 80)? as u64)
}

/// Sniff the leading bytes. `total` is the full length when the whole file is known (it decides binary STL,
/// which has no signature); `None` while the transfer is still running.
pub(crate) fn sniff(head: &[u8], total: Option<u64>) -> Sniffed {
    use Format::*;
    let complete = total.is_some_and(|t| t as usize == head.len());
    if let Some(what) = forbidden(head) {
        return Sniffed::Forbidden(what);
    }
    let b = head;
    let f = if b.starts_with(b"\x89PNG\r\n\x1a\n") {
        Png
    } else if b.starts_with(b"\xff\xd8\xff") {
        Jpeg
    } else if b.len() >= 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WEBP" {
        Webp
    } else if b.starts_with(b"II*\0") || b.starts_with(b"MM\0*") || b.starts_with(b"II+\0") || b.starts_with(b"MM\0+") {
        Tiff
    } else if b.starts_with(b"BM") && matches!(u32le(b, 14), Some(12 | 16 | 40 | 52 | 56 | 64 | 108 | 124)) {
        Bmp
    } else if b.starts_with(b"\xabKTX 20\xbb\r\n\x1a\n") {
        Ktx2
    } else if b.starts_with(b"DDS ") && u32le(b, 4) == Some(124) {
        Dds
    } else if b.starts_with(b"\x76\x2f\x31\x01") {
        Exr
    } else if b.starts_with(b"#?RADIANCE\n") || b.starts_with(b"#?RGBE\n") {
        Hdr
    } else if b.starts_with(b"glTF") && matches!(u32le(b, 4), Some(1 | 2)) {
        Glb
    } else if b.starts_with(b"Kaydara FBX Binary  \0") {
        Fbx
    } else if b.starts_with(b"PXR-USDC") {
        Usdc
    } else if b.starts_with(b"BLENDER") {
        Blend
    } else if b.starts_with(b"PK\x03\x04") {
        if usdz_first_entry(b) {
            Usdz
        } else {
            Zip
        }
    } else if b.starts_with(b"\x1f\x8b") {
        if gzip_blend(b) {
            Blend
        } else {
            Gzip
        }
    } else if b.starts_with(b"\x28\xb5\x2f\xfd") {
        Zstd
    } else if b.starts_with(b"ply\n") || b.starts_with(b"ply\r\n") {
        let rest = if b.starts_with(b"ply\n") { &b[4..] } else { &b[5..] };
        if rest.starts_with(b"format ") {
            Ply
        } else {
            Text
        }
    } else if is_text(b, complete) {
        let t = skip_ws(strip_bom(b));
        if t.starts_with(b"#usda ") {
            Usda
        } else if t.starts_with(b"; FBX") {
            Fbx
        } else if starts_with_ci(t, b"solid") && {
            let s = String::from_utf8_lossy(t);
            s.contains("facet") || s.contains("endsolid")
        } {
            Stl
        } else if t.starts_with(b"{") {
            // glTF JSON names its required `asset`; usually first, but the head may not reach it (checked again on
            // the whole file by `classify_final`).
            if String::from_utf8_lossy(t).contains("\"asset\"") {
                Gltf
            } else {
                Json
            }
        } else if t.starts_with(b"[") {
            Json
        } else if is_obj(b, complete) {
            Obj
        } else if is_mtl(b, complete) {
            Mtl
        } else {
            Text
        }
    } else if total.is_some_and(|t| binary_stl_len(b) == Some(t) && t > 84) {
        Stl
    } else {
        Data
    };
    Sniffed::Format(f)
}

fn wrong_type(kind: Kind, got: &str) -> Refusal {
    Refusal::new(
        "wrong_type",
        format!("expected {}, but the bytes are {got}", kind.expects()),
    )
}

/// Early check while the transfer runs, on the first [`SNIFF_LEN`] bytes: refuse as soon as the bytes cannot be
/// the requested kind. `declared` is the Content-Length, `max_bytes` the cap (for the binary STL size test).
pub(crate) fn early_check(head: &[u8], kind: Kind, declared: Option<u64>, max_bytes: u64) -> Result<(), Refusal> {
    match sniff(head, None) {
        Sniffed::Forbidden(what) if is_html(head) => Err(wrong_type(kind, what)),
        Sniffed::Forbidden(what) => Err(Refusal::new(
            "executable",
            format!("the bytes are {what}; executables, scripts and installers are never saved"),
        )),
        Sniffed::Format(f) if kind.fits(f) => Ok(()),
        // Decided on the complete file: a binary STL (no signature, size given by its triangle count) or glTF
        // JSON whose `asset` is beyond the head.
        Sniffed::Format(Format::Json) if kind == Kind::Model => Ok(()),
        Sniffed::Format(Format::Data)
            if kind == Kind::Model
                && binary_stl_len(head)
                    .is_some_and(|n| n > 84 && n <= max_bytes && declared.is_none_or(|d| d == n)) =>
        {
            Ok(())
        }
        Sniffed::Format(f) => Err(wrong_type(kind, &format!("{} ({})", f.describe(), f.ext()))),
    }
}

/// glTF JSON whose `asset` comes after the first [`SNIFF_LEN`] bytes (keys in alphabetical order, say).
/// Only files up to 64 MiB are parsed for this.
fn whole_file_is_gltf(path: &Path) -> bool {
    let small = std::fs::metadata(path).is_ok_and(|m| m.len() <= 64 << 20);
    small
        && std::fs::read(path)
            .ok()
            .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
            .is_some_and(|v| v.get("asset").is_some_and(|a| a.is_object()))
}

/// Final type of the complete download at `path` (`total` bytes), which must fit `kind`.
pub(crate) fn classify_final(path: &Path, total: u64, kind: Kind) -> Result<Format, Refusal> {
    let mut head = Vec::with_capacity(SNIFF_LEN.min(total as usize));
    std::fs::File::open(path)
        .and_then(|f| f.take(SNIFF_LEN as u64).read_to_end(&mut head))
        .map_err(|e| Refusal::new("write", format!("could not read back the download: {e}")))?;
    let mut f = match sniff(&head, Some(total)) {
        Sniffed::Forbidden(what) if is_html(&head) => return Err(wrong_type(kind, what)),
        Sniffed::Forbidden(what) => {
            return Err(Refusal::new(
                "executable",
                format!("the bytes are {what}; executables, scripts and installers are never saved"),
            ))
        }
        Sniffed::Format(f) => f,
    };
    if f == Format::Json && whole_file_is_gltf(path) {
        f = Format::Gltf;
    }
    if total == 0 {
        return Err(wrong_type(kind, "empty (0 bytes)"));
    }
    if kind.fits(f) {
        Ok(f)
    } else {
        Err(wrong_type(kind, &format!("{} ({})", f.describe(), f.ext())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmt(b: &[u8]) -> Format {
        match sniff(b, Some(b.len() as u64)) {
            Sniffed::Format(f) => f,
            Sniffed::Forbidden(w) => panic!("forbidden: {w}"),
        }
    }

    fn pad(sig: &[u8], n: usize) -> Vec<u8> {
        let mut v = sig.to_vec();
        v.resize(n.max(sig.len()), 0x11);
        v
    }

    fn gzip(data: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(data).unwrap();
        e.finish().unwrap()
    }

    fn bmp() -> Vec<u8> {
        let mut v = b"BM".to_vec();
        v.resize(14, 0);
        v.extend_from_slice(&40u32.to_le_bytes());
        v.resize(64, 0);
        v
    }

    fn usdz(first: &str) -> Vec<u8> {
        let mut v = b"PK\x03\x04".to_vec();
        v.resize(26, 0);
        v.extend_from_slice(&(first.len() as u16).to_le_bytes());
        v.extend_from_slice(&0u16.to_le_bytes());
        v.extend_from_slice(first.as_bytes());
        v.resize(128, 0);
        v
    }

    fn binary_stl(tris: u32) -> Vec<u8> {
        let mut v = b"solid binary but not text".to_vec();
        v.resize(80, 0);
        v.extend_from_slice(&tris.to_le_bytes());
        v.resize(84 + 50 * tris as usize, 0);
        v
    }

    #[test]
    fn every_image_format_is_recognised() {
        let mut dds = b"DDS ".to_vec();
        dds.extend_from_slice(&124u32.to_le_bytes());
        for (bytes, f) in [
            (pad(b"\x89PNG\r\n\x1a\n", 64), Format::Png),
            (pad(b"\xff\xd8\xff\xe0", 64), Format::Jpeg),
            (pad(b"RIFF\x10\0\0\0WEBPVP8 ", 64), Format::Webp),
            (pad(b"II*\0", 64), Format::Tiff),
            (pad(b"MM\0*", 64), Format::Tiff),
            (pad(b"II+\0", 64), Format::Tiff),
            (bmp(), Format::Bmp),
            (pad(b"\xabKTX 20\xbb\r\n\x1a\n", 64), Format::Ktx2),
            (pad(&dds, 64), Format::Dds),
            (pad(b"\x76\x2f\x31\x01", 64), Format::Exr),
            (
                b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n".to_vec(),
                Format::Hdr,
            ),
            (b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n".to_vec(), Format::Hdr),
        ] {
            assert_eq!(fmt(&bytes), f);
            for k in [Kind::Image, Kind::Texture, Kind::Other] {
                assert!(k.fits(f), "{f:?} for {k:?}");
            }
            assert_eq!(Kind::Hdri.fits(f), matches!(f, Format::Exr | Format::Hdr), "{f:?}");
            assert!(!Kind::Model.fits(f));
        }
        // "BM" alone (e.g. text starting with BM) is not a bitmap.
        assert_eq!(fmt(b"BMW owners manual\n"), Format::Text);
    }

    #[test]
    fn every_model_format_is_recognised() {
        let mut glb = b"glTF".to_vec();
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&64u32.to_le_bytes());
        glb.resize(64, 0);
        for (bytes, f) in [
            (glb, Format::Glb),
            (b"{\n  \"asset\": {\"version\": \"2.0\"}, \"scenes\": []}".to_vec(), Format::Gltf),
            (b"\xEF\xBB\xBF{\"asset\":{\"version\":\"2.0\"}}".to_vec(), Format::Gltf),
            (b"# Blender OBJ\nmtllib a.mtl\no Cube\nv 1 1 1\nv 0 0 0\nvn 0 0 1\nusemtl m\ns off\nf 1//1 2//1 \\\n 3//1\n".to_vec(), Format::Obj),
            (b"solid cube\n facet normal 0 0 1\n  outer loop\n".to_vec(), Format::Stl),
            (binary_stl(3), Format::Stl),
            (b"ply\nformat ascii 1.0\nelement vertex 8\n".to_vec(), Format::Ply),
            (b"ply\r\nformat binary_little_endian 1.0\r\n".to_vec(), Format::Ply),
            (pad(b"Kaydara FBX Binary  \0\x1a\0", 64), Format::Fbx),
            (b"; FBX 7.4.0 project file\nFBXHeaderExtension:  {\n".to_vec(), Format::Fbx),
            (b"#usda 1.0\n(\n    defaultPrim = \"root\"\n)\n".to_vec(), Format::Usda),
            (pad(b"PXR-USDC\0\x09", 64), Format::Usdc),
            (usdz("scene.usdc"), Format::Usdz),
            (pad(b"BLENDER-v300REND", 64), Format::Blend),
            (pad(b"BLENDER17-01v0500", 64), Format::Blend),
            (gzip(&pad(b"BLENDER-v293", 4096)), Format::Blend),
        ] {
            assert_eq!(fmt(&bytes), f);
            assert!(Kind::Model.fits(f) && Kind::Other.fits(f), "{f:?}");
            assert!(!Kind::Image.fits(f) && !Kind::Hdri.fits(f), "{f:?}");
        }
    }

    #[test]
    fn other_data_gets_an_inert_extension() {
        for (bytes, f) in [
            (b"{\"error\": \"denied\"}".to_vec(), Format::Json),
            (b"[1, 2, 3]".to_vec(), Format::Json),
            (b"hello\nworld\n".to_vec(), Format::Text),
            (b"newmtl wood\nKd 0.5 0.4 0.3\nmap_Kd wood.jpg\n".to_vec(), Format::Mtl),
            (usdz("readme.txt"), Format::Zip),
            (gzip(b"just some text"), Format::Gzip),
            (pad(b"\x28\xb5\x2f\xfd", 64), Format::Zstd),
            (vec![0u8, 1, 2, 3, 250, 251], Format::Data),
            // A wrong triangle count is not a binary STL.
            (
                {
                    let mut v = binary_stl(3);
                    v.push(0);
                    v
                },
                Format::Data,
            ),
        ] {
            assert_eq!(fmt(&bytes), f);
            assert!(Kind::Other.fits(f));
            assert!(!Kind::Model.fits(f) && !Kind::Image.fits(f), "{f:?}");
        }
        for f in [Format::Text, Format::Json, Format::Data, Format::Zip] {
            assert!(!["exe", "sh", "html", "js", "bat", "cmd", "app", "svg"].contains(&f.ext()));
        }
    }

    #[test]
    fn executables_scripts_and_installers_are_refused_for_every_kind() {
        let lnk = b"\x4c\x00\x00\x00\x01\x14\x02\x00\x00\x00\x00\x00\xc0\x00\x00\x00\x00\x00\x00\x46";
        let cases: Vec<Vec<u8>> = vec![
            pad(b"\x7fELF\x02\x01\x01", 64),
            pad(b"\xfe\xed\xfa\xce", 64),
            pad(b"\xfe\xed\xfa\xcf", 64),
            pad(b"\xce\xfa\xed\xfe", 64),
            pad(b"\xcf\xfa\xed\xfe\x07\0\0\x01", 64),
            pad(b"\xca\xfe\xba\xbe\0\0\0\x02", 64),
            pad(b"\xca\xfe\xba\xbf", 64),
            pad(b"MZ\x90\0", 64),
            b"#!/bin/sh\nrm -rf ~\n".to_vec(),
            b"\xEF\xBB\xBF#!/usr/bin/env python3\n".to_vec(),
            pad(lnk, 80),
            pad(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", 512),
            pad(b"xar!\0\x1c", 64),
            pad(b"!<arch>\ndebian-binary   ", 64),
            pad(b"\xed\xab\xee\xdb\x03\0", 64),
            b"[InternetShortcut]\nURL=file:///C:/evil.exe\n".to_vec(),
            b"[Shell]\nCommand=2\n".to_vec(),
            b"[Desktop Entry]\nExec=sh -c evil\n".to_vec(),
        ];
        for b in &cases {
            assert!(
                matches!(sniff(b, Some(b.len() as u64)), Sniffed::Forbidden(_)),
                "{:?}",
                &b[..8]
            );
            for k in [Kind::Image, Kind::Texture, Kind::Hdri, Kind::Model, Kind::Other] {
                let r = early_check(b, k, None, u64::MAX).unwrap_err();
                assert_eq!(r.code, "executable", "{k:?} {:?}", &b[..8]);
            }
        }
    }

    #[test]
    fn html_pages_are_refused_for_every_kind() {
        for page in [
            &b"<!DOCTYPE html><html><body>Sign in</body></html>"[..],
            b"<!doctype HTML>\n<title>404</title>",
            b"\n\n   <html lang=\"en\">",
            b"\xEF\xBB\xBF<HTML>",
            b"<?xml version=\"1.0\"?>\n<!DOCTYPE html PUBLIC \"-//W3C//DTD XHTML 1.0//EN\">",
            b"<!-- cdn error -->\n<html>",
            b"<head><meta charset=utf-8>",
            b"<body>",
            b"<script>location='/login'</script>",
            b"<p>Access denied</p>",
            b"<a href=\"/login\">Moved</a>",
            b"<title>Just a moment...</title>",
            b"<div class=\"err\">",
            b"<iframe src=x>",
        ] {
            assert!(is_html(page), "{}", String::from_utf8_lossy(page));
            for k in [Kind::Image, Kind::Texture, Kind::Hdri, Kind::Model, Kind::Other] {
                let r = early_check(page, k, None, u64::MAX).unwrap_err();
                assert_eq!(r.code, "wrong_type", "{k:?}");
                assert!(r.message.contains("HTML page"), "{}", r.message);
            }
        }
        // Not HTML: XML, SVG, text mentioning tags, an `<abbr>`-like prefix.
        for not in [
            &b"<?xml version=\"1.0\"?><COLLADA>"[..],
            b"<svg xmlns=\"http://www.w3.org/2000/svg\"/>",
            b"see <html> in the docs",
            b"<abbr>x</abbr>",
            b"<bogus>",
        ] {
            assert!(!is_html(not), "{}", String::from_utf8_lossy(not));
        }
    }

    #[test]
    fn kind_mismatch_is_wrong_type_early_and_final() {
        let png = pad(b"\x89PNG\r\n\x1a\n", 64);
        assert!(early_check(&png, Kind::Texture, None, u64::MAX).is_ok());
        assert_eq!(
            early_check(&png, Kind::Hdri, None, u64::MAX).unwrap_err().code,
            "wrong_type"
        );
        assert_eq!(
            early_check(&png, Kind::Model, None, u64::MAX).unwrap_err().code,
            "wrong_type"
        );
        let json = b"{\"error\": \"not found\"}";
        assert_eq!(
            early_check(json, Kind::Image, None, u64::MAX).unwrap_err().code,
            "wrong_type"
        );
        // Model: JSON and signature-less binaries wait for the complete file.
        assert!(early_check(json, Kind::Model, None, u64::MAX).is_ok());
        let stl = binary_stl(1000);
        assert!(early_check(&stl[..SNIFF_LEN.min(stl.len())], Kind::Model, None, u64::MAX).is_ok());
        assert!(early_check(&stl[..1024], Kind::Model, Some(stl.len() as u64), u64::MAX).is_ok());
        assert_eq!(
            early_check(&stl[..1024], Kind::Model, Some(12345), u64::MAX)
                .unwrap_err()
                .code,
            "wrong_type"
        );
        assert_eq!(
            early_check(&stl[..1024], Kind::Model, None, 1000).unwrap_err().code,
            "wrong_type"
        );
        assert_eq!(
            early_check(&stl[..1024], Kind::Image, None, u64::MAX).unwrap_err().code,
            "wrong_type"
        );
    }

    #[test]
    fn final_classification_reads_the_whole_file_when_needed() {
        let dir = std::env::temp_dir().join(format!("nbfetch-sniff-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // glTF with `asset` far beyond the sniff window.
        let mut gltf = String::from("{\"accessors\": [");
        while gltf.len() < SNIFF_LEN + 1000 {
            gltf.push_str("{\"count\": 3, \"type\": \"VEC3\"},");
        }
        gltf.push_str("{}], \"asset\": {\"version\": \"2.0\"}}");
        let p = dir.join("late.json");
        std::fs::write(&p, &gltf).unwrap();
        assert_eq!(
            classify_final(&p, gltf.len() as u64, Kind::Model).unwrap(),
            Format::Gltf
        );
        std::fs::write(&p, b"{\"accessors\": []}").unwrap();
        assert_eq!(classify_final(&p, 17, Kind::Model).unwrap_err().code, "wrong_type");
        assert_eq!(classify_final(&p, 17, Kind::Other).unwrap(), Format::Json);
        let stl = binary_stl(2000);
        std::fs::write(&p, &stl).unwrap();
        assert_eq!(classify_final(&p, stl.len() as u64, Kind::Model).unwrap(), Format::Stl);
        std::fs::write(&p, b"").unwrap();
        assert_eq!(classify_final(&p, 0, Kind::Other).unwrap_err().code, "wrong_type");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn kinds_parse() {
        for k in ["image", "texture", "hdri", "model", "other", "IMAGE"] {
            assert_eq!(Kind::parse(k).unwrap().name(), k.to_ascii_lowercase());
        }
        assert!(Kind::parse("exe").is_none());
    }
}
