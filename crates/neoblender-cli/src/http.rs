use crate::{mcp::render_preview_sampled, requests};
use neoblender_dsl::EditorSession;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;

const MAX_BODY: usize = 16 * 1024 * 1024;
type Response = (&'static str, &'static str, Vec<u8>);

fn error(status: &'static str, message: &str) -> Response {
    (
        status,
        "application/json",
        json!({"ok": false, "error":message}).to_string().into_bytes(),
    )
}

// Only a complete request may modify the live scene. In particular, never
// turn a truncated JSON object into an empty script with reset=true.
fn read_body(reader: &mut impl BufRead) -> Result<Vec<u8>, Response> {
    let bad = |s| error("400 Bad Request", s);
    let mut len = None;
    let mut header = String::new();
    loop {
        header.clear();
        if reader.read_line(&mut header).unwrap_or(0) == 0 {
            return Err(bad("incomplete headers"));
        }
        if header == "\r\n" || header == "\n" {
            break;
        }
        let (name, value) = header.split_once(':').ok_or_else(|| bad("invalid header"))?;
        if name.trim().eq_ignore_ascii_case("transfer-encoding") {
            return Err(bad("send JSON with Content-Length"));
        }
        if name.trim().eq_ignore_ascii_case("content-length") {
            let n = value
                .trim()
                .parse::<usize>()
                .map_err(|_| bad("invalid Content-Length"))?;
            if len.replace(n).is_some() {
                return Err(bad("duplicate Content-Length"));
            }
        }
    }
    let len = len.unwrap_or(0);
    if len > MAX_BODY {
        return Err(error("413 Payload Too Large", "request body exceeds 16 MiB"));
    }
    let mut body = vec![0; len];
    reader
        .read_exact(&mut body)
        .map_err(|_| bad("incomplete request body"))?;
    Ok(body)
}

fn arguments(body: &[u8], path: &str) -> Result<Value, String> {
    if body.is_empty() && path == "/render" {
        return Ok(json!({}));
    }
    let v: Value = serde_json::from_slice(body).map_err(|e| format!("invalid JSON: {e}"))?;
    if !v.is_object() {
        return Err("expected a JSON object".into());
    }
    Ok(v)
}

fn post(session: &mut EditorSession, path: &str, args: &Value) -> Result<Response, String> {
    let (w, h) = requests::size(args, (512, 512))?;
    match path {
        "/eval" => {
            let aspect = w as f64 / h as f64;
            session.set_shot_aspect(aspect);
            let edit = requests::evaluate(session, args, true)?;
            let lint = match &edit.pose {
                Some(ev) => session.lint_at(ev, true, aspect),
                None => session.lint(true, aspect),
            };
            let mut resp = json!({"ok": true, "summary": edit.summary, "diff": edit.diff,
                "lint_clean": lint.is_clean(), "lint_text": lint.to_compact_text(), "warnings": session.warnings()});
            if let Some(ev) = &edit.pose {
                resp["frame"] = json!(ev.frame);
            }
            if let Some(rep) = edit.expectation {
                resp["expect_text"] = json!(rep.to_compact_text());
                resp["expect"] = json!(rep);
            }
            Ok(("200 OK", "application/json", resp.to_string().into_bytes()))
        }
        "/render" => {
            let frame = requests::frame(args)?;
            let mode = match args.get("mode") {
                Some(v) => v.as_str().ok_or("mode must be a string")?,
                None => "quad",
            };
            let studio_samples = requests::studio_samples(args, mode != "pathtrace")?;
            let (background, opts) = requests::render_options(&session.scene, args, mode, (w, h))?;
            let png = if mode == "pathtrace" {
                let _core = neoblender_render::studio_render_scope(&session.scene);
                let ev = session.evaluate_frame(frame.unwrap_or(session.scene.timeline.start_frame as f64));
                let (img, _) = background.render(&session.scene, &ev, &opts)?;
                img.encode_png()
            } else {
                render_preview_sampled(
                    &session.scene,
                    mode,
                    w,
                    h,
                    frame,
                    requests::flag(args, "wireframe", false)?,
                    studio_samples,
                )?
            };
            Ok(("200 OK", "image/png", png))
        }
        _ => Ok(error("404 Not Found", "not found")),
    }
}

fn reply(stream: &mut impl Write, (status, ctype, payload): Response) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    )?;
    stream.write_all(&payload)
}

pub fn run_http_server(port: u16) -> Result<(), String> {
    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    eprintln!("NeoBlender HTTP worker listening on http://{}", addr);
    let mut session = EditorSession::new();
    let mut live = crate::live::LiveTap::from_env();

    for stream in listener.incoming().flatten() {
        let mut s = stream;
        let mut reader = BufReader::new(&s);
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

        let body = match read_body(&mut reader) {
            Err(response) => {
                let _ = reply(&mut s, response);
                continue;
            }
            Ok(bytes) => bytes,
        };
        let t_call = crate::live::now_ms();
        let mut args = Value::Null;
        let (status, ctype, payload) = match (method, path) {
            ("GET", "/health") => (
                "200 OK",
                "application/json",
                json!({"ok": true, "engine": "neoblender", "version": env!("CARGO_PKG_VERSION"),
                       "live": live.as_ref().and_then(|t| t.view())})
                .to_string()
                .into_bytes(),
            ),
            ("GET", "/observe") => {
                let sum = neoblender_ir::SceneSummary::from_scene(&session.scene);
                (
                    "200 OK",
                    "application/json",
                    serde_json::to_vec(&sum).unwrap_or_default(),
                )
            }
            ("POST", "/eval" | "/render") => arguments(&body, path)
                .and_then(|v| {
                    args = v;
                    post(&mut session, path, &args)
                })
                .unwrap_or_else(|e| error("400 Bad Request", &e)),
            _ => error("404 Not Found", "not found"),
        };
        if let (Some(tap), "POST") = (live.as_mut(), method) {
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
                &session.scene,
            );
        }
        let _ = reply(&mut s, (status, ctype, payload));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pathtrace_uses_the_requested_film_budget_device_and_display() {
        use neoblender_render::{FilmBackground, PathTraceOptions, RenderDevice, ViewTransform};
        let mut s = EditorSession::new();
        let src = r#"body=sphere(.75,24,12) | mat("clear_glass",alpha=1,transmission=.98)
cam("front",pos=(.3,-3.7,.2),target=(0,0,0),lens=42)"#;
        post(&mut s, "/eval", &json!({"code":src})).unwrap();
        let mut args = json!({"mode":"pathtrace","width":97,"height":71,
            "transparent":true,"quality":"draft","glass_samples":9,"denoise":false,
            "device":"auto","seed":0,"look":"standard","exposure":-0.75});
        let result = post(&mut s, "/render", &args).unwrap();
        let frame = s.evaluate_frame(s.scene.timeline.start_frame as f64);
        let opts = PathTraceOptions {
            width: 97,
            height: 71,
            samples: neoblender_render::quality_samples("draft").unwrap(),
            device: RenderDevice::Cpu,
            denoise: false,
            glass_samples: 9,
            seed: 0,
            view: ViewTransform::Standard,
            exposure: -0.75,
            ..Default::default()
        };
        let img = FilmBackground::Transparent.render(&s.scene, &frame, &opts).unwrap().0;
        assert_eq!(result.1, "image/png");
        assert!(result.2 == img.encode_png());
        assert!(img.rgba.chunks_exact(4).any(|px| px[3] == 0));
        assert!(img.rgba.chunks_exact(4).any(|px| px[3] == 255));
        let mut contact = args.clone();
        contact["contact_shadow"] = json!({"z":-0.75, "radius":0.9, "opacity":0.65});
        let shaded = post(&mut s, "/render", &contact).unwrap();
        let film = FilmBackground::Contact(neoblender_render::ContactShadow::new(-0.75, 0.9, 0.65).unwrap());
        assert!(shaded.2 == film.render(&s.scene, &frame, &opts).unwrap().0.encode_png());
        assert!(shaded.2 != result.2);
        let invalid = [
            json!({"contact_shadow":null}),
            json!({"contact_shadow":[0,1,1]}),
            json!({"contact_shadow":{"z":0,"radius":1}}),
            json!({"contact_shadow":{"z":0,"radius":0,"opacity":1}}),
            json!({"contact_shadow":{"z":0,"radius":"1","opacity":1}}),
            json!({"contact_shadow":{"z":0,"radius":1,"opacity":1,"other":false}}),
            json!({"contact_shadow":{"z":0,"radius":1,"opacity":1},"transparent":false}),
            json!({"transparent":"true"}),
            json!({"transparent":null}),
            json!({"transparent":1}),
            json!({"mode":"iso"}),
            json!({"device":"gpu"}),
            json!({"device":"unavailable"}),
            json!({"device":false}),
            json!({"look":"bad"}),
            json!({"exposure":"1"}),
            json!({"look":false}),
            json!({"quality":"bad"}),
            json!({"quality":1}),
        ];
        for edit in invalid {
            let mut bad = args.clone();
            bad.as_object_mut().unwrap().extend(edit.as_object().unwrap().clone());
            assert!(post(&mut s, "/render", &bad).is_err(), "{bad}");
        }
        args["transparent"] = json!(false);
        let opaque = post(&mut s, "/render", &args).unwrap();
        assert!(opaque.2 == neoblender_render::render_pathtrace(&s.scene, &frame, &opts).encode_png());
        assert!(opaque.2 != result.2);
        args["exposure"] = json!(0.);
        assert!(opaque.2 != post(&mut s, "/render", &args).unwrap().2);
    }

    #[test]
    fn http_glass_budget_requires_tracing_and_respects_the_base() {
        let mut s = EditorSession::new();
        post(
            &mut s,
            "/eval",
            &json!({"code":"part=cube(1) | mat(\"clear_glass\", transmission=.98)"}),
        )
        .unwrap();
        for args in [
            json!({"seed":0}),
            json!({"mode":"pathtrace","seed":null}),
            json!({"mode":"pathtrace","seed":-1}),
            json!({"mode":"pathtrace","seed":false}),
            json!({"mode":"pathtrace","seed":123.5}),
            json!({"mode":"pathtrace","seed":4294967296u64}),
            json!({"glass_samples":3}),
            json!({"mode":"pathtrace","samples":4,"glass_samples":3}),
            json!({"mode":"pathtrace","samples":1,"glass_samples":false}),
        ] {
            assert!(post(&mut s, "/render", &args).is_err());
        }
        let mut query =
            json!({"width":56,"height":42,"mode":"pathtrace","samples":1,"glass_samples":5,"denoise":false});
        let focused = post(&mut s, "/render", &query).unwrap();
        assert_eq!(focused.1, "image/png");
        query["seed"] = json!(42);
        assert!(focused.2 == post(&mut s, "/render", &query).unwrap().2);
        query["seed"] = json!(0);
        let first = post(&mut s, "/render", &query).unwrap().2;
        assert!(focused.2 != first);
        query["seed"] = json!(u32::MAX);
        assert!(first != post(&mut s, "/render", &query).unwrap().2);
        query.as_object_mut().unwrap().remove("seed");
        query.as_object_mut().unwrap().remove("glass_samples");
        assert!(focused.2 != post(&mut s, "/render", &query).unwrap().2);
    }

    #[test]
    fn studio_sampling_is_shared_by_http_and_mcp() {
        let mut s = EditorSession::new();
        post(&mut s, "/eval", &json!({"code":"part=cube(1)"})).unwrap();
        for n in [0, 2, 8, 32] {
            assert!(post(&mut s, "/render", &json!({"studio_samples":n})).is_err());
        }
        assert!(post(&mut s, "/render", &json!({"mode":"pathtrace","studio_samples":4})).is_err());
        let args = json!({"width":99,"height":67,"studio_samples":16,"mode":"quad"});
        let result = post(&mut s, "/render", &args).unwrap();
        assert_eq!(
            result.2,
            render_preview_sampled(
                &s.scene,
                "quad",
                99,
                67,
                None,
                false,
                neoblender_render::StudioSamples::Sixteen
            )
            .unwrap()
        );
    }

    #[test]
    fn requested_frame_is_shared_by_http_checks_and_stills() {
        let mut s = EditorSession::new();
        let model = include_str!("../tests/fixtures/hinge.nb");
        let req = json!({"code":model,"require_expect":true,"frame":10.});
        let output = post(&mut s, "/eval", &req).unwrap();
        let value: Value = serde_json::from_slice(&output.2).unwrap();
        assert_eq!(value["expect"]["passed"], 3);
        assert_eq!(value["summary"]["objects"]["pin"]["pos"][0], 1.);
        assert_eq!(value["frame"], 10.);
        for bad in [json!(null), json!("1"), json!(true)] {
            assert!(post(&mut s, "/eval", &json!({"code":"","frame":bad})).is_err());
            assert!(post(&mut s, "/render", &json!({"frame":bad})).is_err());
        }
        let failed = json!({"code":"discard=cube(1)","require_expect":true,"frame":0.,"reset":false});
        assert!(post(&mut s, "/eval", &failed).unwrap_err().contains("EXPECT"));
        assert!(!s.scene.objects.contains_key("discard") && s.scene.objects.contains_key("pin"));
        for mode in ["cam", "pathtrace"] {
            let mut render = |f: f64| {
                post(
                    &mut s,
                    "/render",
                    &json!({"mode":mode,"frame":f,"width":56,"height":32,"samples":1,"denoise":false}),
                )
                .unwrap()
                .2
            };
            let (first, last) = (render(0.), render(10.));
            assert_ne!(first, last);
            assert_eq!(first, render(0.));
        }
    }

    #[test]
    fn incomplete_requests_do_not_reach_the_evaluator() {
        for data in [
            "Content-Length: 2\r\n",
            "Content-Length: 3\r\n\r\n{}",
            "Content-Length: abc\n\n",
            "Content-Length: 1\ncontent-length: 2\n\n{}",
            "Transfer-Encoding: chunked\n\n",
        ] {
            assert_eq!(read_body(&mut data.as_bytes()).unwrap_err().0, "400 Bad Request");
        }
        let big = format!("Content-Length: {}\r\n\r\n", MAX_BODY + 1);
        assert_eq!(read_body(&mut big.as_bytes()).unwrap_err().0, "413 Payload Too Large");
        assert_eq!(read_body(&mut &b"Content-Length: 2\n\n{}"[..]).unwrap(), b"{}");
    }

    #[test]
    fn http_rejects_malformed_edits_and_rolls_back_missing_or_failed_expectations() {
        let mut session = EditorSession::new();
        let model = "plate = cube(1) | ground()\nknob = cube(0.2) | on(plate)\nexpect(\"touch\", knob, plate)";
        let ok = post(&mut session, "/eval", &json!({"code":model,"require_expect":true})).unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&ok.2).unwrap()["expect"]["passed"], 1);
        for data in [
            "",
            "{",
            "{}",
            "[]",
            "null",
            r#"{"code":77}"#,
            r#"{"code":"","reset":"false"}"#,
            r#"{"code":"","width":0}"#,
            r#"{"code":"","require_expect":"false"}"#,
        ] {
            assert!(arguments(data.as_bytes(), "/eval")
                .and_then(|a| post(&mut session, "/eval", &a))
                .is_err());
        }
        for args in [
            json!({"code":"b = cube(1)", "require_expect":true}),
            json!({"code":"knob = knob | move(0,0,0.1)", "reset":false,"require_expect":true}),
        ] {
            assert!(post(&mut session, "/eval", &args).unwrap_err().contains("EXPECT"));
        }
        assert_eq!(session.scene.objects.len(), 2);
        post(
            &mut session,
            "/eval",
            &json!({"code":"plate = plate | scale(1,1,2)","reset":false,"require_expect":true}),
        )
        .unwrap();
        assert_eq!(session.scene.objects["knob"].transform.translation[2], 2.);
        let png = post(&mut session, "/render", &json!({"mode":"iso","width":63,"height":37})).unwrap();
        assert!(png.2.starts_with(b"\x89PNG"));
        assert!(post(&mut session, "/render", &json!({"width":4294967296u64})).is_err());
        // An explicit empty script still intentionally clears a scene.
        post(&mut session, "/eval", &json!({"code":""})).unwrap();
        assert!(session.scene.objects.is_empty());
    }
}
