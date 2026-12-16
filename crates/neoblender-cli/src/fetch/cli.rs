//! `neoblender fetch <https-url> --kind image|texture|hdri|model|other [--dir DIR] [--name NAME] [--max-mb N]
//! [--json]`.

use super::{download, Kind, Options, MAX_BYTES};
use crate::{artifact, json_mode};
use std::path::PathBuf;
use std::time::Instant;

/// Error messages of refused downloads start with this, followed by the refusal code and `]: `.
pub(crate) const REFUSED_PREFIX: &str = "fetch refused [";
const USAGE: &str = "usage: neoblender fetch <https-url> --kind image|texture|hdri|model|other [--dir DIR] [--name NAME] [--max-mb N] [--json]";

pub(crate) fn cmd_fetch(args: &[String]) -> Result<(), String> {
    let mut url: Option<String> = None;
    let mut kind: Option<Kind> = None;
    let mut dir = PathBuf::from("assets/downloads");
    let mut name: Option<String> = None;
    let mut max_bytes = MAX_BYTES;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let value = || {
            args.get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .cloned()
                .ok_or_else(|| format!("{flag} requires a value; {USAGE}"))
        };
        match flag {
            "--kind" => {
                let v = value()?;
                kind = Some(Kind::parse(&v).ok_or_else(|| {
                    format!("invalid value '{v}' for --kind; use image, texture, hdri, model or other")
                })?);
                i += 2;
            }
            "--dir" => {
                dir = PathBuf::from(value()?);
                i += 2;
            }
            "--name" => {
                name = Some(value()?);
                i += 2;
            }
            "--max-mb" => {
                let v = value()?;
                let mb = v
                    .parse::<f64>()
                    .ok()
                    .filter(|m| m.is_finite() && *m > 0.0)
                    .ok_or_else(|| format!("invalid value '{v}' for --max-mb; give a positive number of MiB"))?;
                if mb > (MAX_BYTES >> 20) as f64 {
                    return Err(format!(
                        "invalid value '{v}' for --max-mb: the cap can only be lowered (at most {})",
                        MAX_BYTES >> 20
                    ));
                }
                max_bytes = ((mb * 1024.0 * 1024.0) as u64).max(1);
                i += 2;
            }
            "--json" => i += 1,
            f if f.starts_with('-') => return Err(format!("unknown fetch option '{f}'; {USAGE}")),
            u if url.is_none() => {
                url = Some(u.to_string());
                i += 1;
            }
            other => return Err(format!("unknown extra argument '{other}'; {USAGE}")),
        }
    }
    let url = url.ok_or_else(|| format!("missing argument: the https URL; {USAGE}"))?;
    let kind = kind.ok_or_else(|| format!("missing argument --kind; {USAGE}"))?;
    super::transfer::install_interrupt_handler();
    let opts = Options {
        name,
        max_bytes,
        ..Options::default()
    };
    let t = Instant::now();
    let d = download(&url, kind, &dir, &opts).map_err(|r| format!("{REFUSED_PREFIX}{}]: {}", r.code, r.message))?;
    let ms = t.elapsed().as_secs_f64() * 1000.0;
    artifact(
        &d.path,
        "download",
        serde_json::json!({
            "format": d.format.ext(), "kind": kind.name(), "sha256": d.sha256, "url": url,
            "final_host": d.final_host, "redirects": d.redirects, "ms": ms
        }),
    );
    if !json_mode() {
        println!(
            "FETCH {}: {} ({}), {} bytes, sha256 {}, from {}{} in {:.0} ms",
            d.path.display(),
            d.format.describe(),
            d.format.ext(),
            d.bytes,
            d.sha256,
            d.final_host,
            match d.redirects {
                0 => String::new(),
                1 => " after 1 redirect".to_string(),
                n => format!(" after {n} redirects"),
            },
            ms
        );
    }
    Ok(())
}

/// `error.details` for a refused download: `{"kind": "fetch_refusal", "refusal": "<code>"}`.
pub(crate) fn refusal_details(e: &str) -> Option<serde_json::Value> {
    let (code, _) = e.strip_prefix(REFUSED_PREFIX)?.split_once("]: ")?;
    Some(serde_json::json!({"kind": "fetch_refusal", "refusal": code}))
}
