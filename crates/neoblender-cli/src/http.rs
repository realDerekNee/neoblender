use crate::mcp::{render_preview_png, sample_timeline_frames};
use neoblender_dsl::SceneSession;
use neoblender_kernel::evaluate_frame;
use neoblender_render::{render_pathtrace, PathTraceOptions};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

pub fn run_http_server(port: u16) -> Result<(), String> {
    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    eprintln!("NeoBlender HTTP worker listening on http://{}", addr);
    let session = Arc::new(Mutex::new(SceneSession::new()));
    let mut live = crate::live::LiveTap::from_env();

    for stream in listener.incoming().flatten() {
        let mut s = stream;
        let mut reader = BufReader::new(s.try_clone().map_err(|e| e.to_string())?);
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).is_err() {
            continue;
        }
        let parts: Vec<&str> = req_line.split_whitespace().collect();
        if parts.len() < 2 {
            continue;
        }
        let method = parts[0];
        let path = parts[1];

        let mut content_len = 0usize;
        loop {
            let mut h = String::new();
            if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                break;
            }
            if let Some((k, v)) = h.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
        }
        let mut body = vec![0u8; content_len.min(16 * 1024 * 1024)];
        if content_len > 0 {
            let _ = reader.read_exact(&mut body);
        }

        let t_call = crate::live::now_ms();
        let (status, ctype, payload): (&str, &str, Vec<u8>) = match (method, path) {
            ("GET", "/health") => (
                "200 OK",
                "application/json",
                json!({"ok": true, "engine": "neoblender", "version": env!("CARGO_PKG_VERSION"),
                       "live": live.as_ref().and_then(|t| t.view())})
                .to_string()
                .into_bytes(),
            ),
            ("GET", "/observe") => {
                let guard = session.lock().unwrap();
                let sum = neoblender_ir::SceneSummary::from_scene(&guard.scene);
                (
                    "200 OK",
                    "application/json",
                    serde_json::to_vec(&sum).unwrap_or_default(),
                )
            }
            ("POST", "/eval") => {
                let v: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                let code = v.get("code").and_then(|x| x.as_str()).unwrap_or("");
                let reset = v.get("reset").and_then(|x| x.as_bool()).unwrap_or(true);
                let mut guard = session.lock().unwrap();
                match guard.eval_script(code, reset) {
                    Ok((sum, diff)) => {
                        // Framing for the picture /render makes: the body's width / height, default 512 x 512.
                        let w = v.get("width").and_then(|x| x.as_u64()).unwrap_or(512).max(1);
                        let h = v.get("height").and_then(|x| x.as_u64()).unwrap_or(512).max(1);
                        let lint = guard.lint(true, w as f64 / h as f64);
                        let mut resp = json!({"ok": true, "summary": sum, "diff": diff, "lint_clean": lint.is_clean(), "lint_text": lint.to_compact_text(), "warnings": guard.warnings()});
                        if let Some(rep) = guard.verify_expectations(None) {
                            resp["expect_text"] = json!(rep.to_compact_text());
                            resp["expect"] = json!(rep);
                        }
                        ("200 OK", "application/json", resp.to_string().into_bytes())
                    }
                    Err(e) => (
                        "400 Bad Request",
                        "application/json",
                        json!({"ok": false, "error": e}).to_string().into_bytes(),
                    ),
                }
            }
            ("POST", "/render") => {
                let v: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
                let mode = v.get("mode").and_then(|x| x.as_str()).unwrap_or("quad");
                let w = v.get("width").and_then(|x| x.as_u64()).unwrap_or(512) as u32;
                let h = v.get("height").and_then(|x| x.as_u64()).unwrap_or(512) as u32;
                let samples = v
                    .get("samples")
                    .and_then(|x| x.as_u64())
                    .map(|x| x as u32)
                    .unwrap_or(neoblender_render::PREVIEW_SPP);
                let guard = session.lock().unwrap();
                let res = if mode == "pathtrace" {
                    let ev = evaluate_frame(&guard.scene, guard.scene.timeline.start_frame as f64);
                    Ok(render_pathtrace(
                        &guard.scene,
                        &ev,
                        &PathTraceOptions {
                            width: w,
                            height: h,
                            samples,
                            denoise: true,
                            ..PathTraceOptions::default()
                        },
                    )
                    .encode_png())
                } else {
                    let _ = sample_timeline_frames(&guard.scene, Some(1));
                    render_preview_png(&guard.scene, mode, w, h)
                };
                match res {
                    Ok(png) => ("200 OK", "image/png", png),
                    Err(e) => (
                        "500 Internal Server Error",
                        "application/json",
                        json!({"error": e}).to_string().into_bytes(),
                    ),
                }
            }
            _ => (
                "404 Not Found",
                "application/json",
                b"{\"error\":\"not found\"}".to_vec(),
            ),
        };

        if let (Some(tap), "POST") = (live.as_mut(), method) {
            let args: Value = serde_json::from_slice(&body).unwrap_or(json!({}));
            let ok = status.starts_with("200");
            let (text, image) = if ctype == "image/png" {
                (String::new(), Some(payload.as_slice()))
            } else {
                // The same compact lines MCP answers with (lint, expect, error), not the whole JSON body.
                let v: Value = serde_json::from_slice(&payload).unwrap_or(json!({}));
                let text = ["lint_text", "expect_text", "error"]
                    .iter()
                    .filter_map(|k| v.get(*k).and_then(|x| x.as_str()))
                    .filter(|x| !x.is_empty())
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join("\n");
                let text = if v
                    .get("lint_text")
                    .and_then(|x| x.as_str())
                    .is_some_and(|x| !x.is_empty())
                {
                    format!("LINT:\n{text}")
                } else {
                    text
                };
                (text, None)
            };
            let tool = path.trim_start_matches('/');
            let guard = session.lock().unwrap();
            tap.emit(
                crate::live::Call {
                    iface: "http",
                    tool,
                    args: &args,
                    ok,
                    text: &text,
                    t_call,
                    image,
                },
                &guard.scene,
            );
        }
        let header = format!(
            "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            status,
            ctype,
            payload.len()
        );
        let _ = s.write_all(header.as_bytes());
        let _ = s.write_all(&payload);
    }
    Ok(())
}
