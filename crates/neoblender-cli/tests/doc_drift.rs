//! The agent-facing docs must not promise what the code doesn't do.
//!
//! SKILL.md (also served as the MCP resource and by `neoblender skill`) and llms.txt are what an agent reads
//! before it writes a line. When they drift from the code the agent pays: PR #11 found SKILL.md telling agents
//! to pass `render:` where the argument was `preview`, and the README's MCP token figure went stale twice. So:
//!
//! - every DSL function and pipe operator named in their code spans must exist, every preset / env / easing /
//!   texture / expect-kind / light-rig value they list must be accepted, and their DSL code blocks must evaluate;
//! - every MCP tool, argument and enum value they name must be in the server's `tools/list`;
//! - every "about N schema tokens" figure (README, README.zh-CN, llms.txt, docs/ARCHITECTURE.md) must be within
//!   5 % of the tool list's size.
//!
//! The idea follows angelo's prompt audit and its coverage-document tests (call-me-sensei-app/angelo, GPL-3.0):
//! check what the model is told against what the code accepts, and let a test fail when one side changes. Only
//! the idea was borrowed; see THIRD_PARTY_NOTICES.md.

use neoblender_dsl::SceneSession;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

const CLI: &str = env!("CARGO_BIN_EXE_neoblender");

fn repo_file(rel: &str) -> String {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// The docs an agent reads.
const AGENT_DOCS: [&str; 2] = ["SKILL.md", "llms.txt"];

/// One code span of a Markdown file: inline `...` or a fenced block (with its language).
struct Span {
    file: &'static str,
    line: usize,
    lang: Option<String>,
    text: String,
}

fn spans(file: &'static str) -> Vec<Span> {
    let md = repo_file(file);
    let mut out = Vec::new();
    let mut fence: Option<(usize, String, String)> = None;
    for (i, line) in md.lines().enumerate() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("```") {
            match fence.take() {
                Some((start, lang, text)) => out.push(Span {
                    file,
                    line: start,
                    lang: Some(lang),
                    text,
                }),
                None => fence = Some((i + 1, rest.trim().to_string(), String::new())),
            }
            continue;
        }
        if let Some((_, _, text)) = fence.as_mut() {
            text.push_str(line);
            text.push('\n');
            continue;
        }
        let parts: Vec<&str> = line.split('`').collect();
        for (k, part) in parts.iter().enumerate() {
            if k % 2 == 1 && k + 1 < parts.len() && !part.is_empty() {
                out.push(Span {
                    file,
                    line: i + 1,
                    lang: None,
                    text: part.to_string(),
                });
            }
        }
    }
    out
}

/// Is this span DSL? Fenced `hb` / `nb` blocks are; inline spans are unless they are a shell command, JSON, a
/// CLI flag, bpy / Python, or prose maths.
fn is_dsl(s: &Span) -> bool {
    match &s.lang {
        Some(l) => l == "hb" || l == "nb",
        None => {
            let t = s.text.trim();
            t.contains('(')
                && !t.starts_with("neoblender")
                && !t.starts_with("cargo")
                && !t.starts_with("./")
                && !t.starts_with('-')
                && !t.starts_with('{')
                && !t.starts_with("nb_")
                && !t.contains("bpy.")
                && !t.contains("import ")
                && !t.contains(" = P/")
                && !t.starts_with("E = ")
        }
    }
}

/// Names called in a DSL span: identifiers right before `(`, not after `.` (methods) and not inside strings.
fn called_names(text: &str) -> Vec<String> {
    let b = text.as_bytes();
    let mut names = Vec::new();
    let mut in_str = false;
    for (i, &c) in b.iter().enumerate() {
        if c == b'"' {
            in_str = !in_str;
        }
        if in_str || c != b'(' {
            continue;
        }
        let mut j = i;
        while j > 0 && (b[j - 1].is_ascii_alphanumeric() || b[j - 1] == b'_') {
            j -= 1;
        }
        if j == i || b[j].is_ascii_digit() || (j > 0 && b[j - 1] == b'.') {
            continue;
        }
        names.push(text[j..i].to_string());
    }
    names
}

fn eval_err(src: &str) -> String {
    SceneSession::new().eval_script(src, true).err().unwrap_or_default()
}

/// A DSL function or pipe operator of this name exists (calling it may still need arguments).
fn dsl_name_exists(name: &str) -> bool {
    !eval_err(&format!("_probe = {name}()")).contains(&format!("unknown function '{name}'"))
        || !eval_err(&format!("_probe = box(1, 1, 1) | {name}()")).contains(&format!("unknown pipe operator '{name}'"))
}

/// Backticked or quoted names listed after `marker` on one line of SKILL.md.
fn listed_after(marker: &str) -> Vec<String> {
    let skill = repo_file("SKILL.md");
    let line = skill
        .lines()
        .find(|l| l.contains(marker))
        .unwrap_or_else(|| panic!("SKILL.md no longer has a line with {marker:?}"));
    let tail = &line[line.find(marker).unwrap() + marker.len()..];
    let tail = tail.split(" (").next().unwrap_or(tail);
    tail.split(|c| c == '`' || c == '"' || c == '|' || c == ',' || c == '·')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .map(str::to_string)
        .collect()
}

#[test]
fn every_dsl_name_in_the_agent_docs_exists() {
    let mut missing = Vec::new();
    let mut checked = BTreeSet::new();
    for file in AGENT_DOCS {
        for s in spans(file).iter().filter(|s| is_dsl(s)) {
            for name in called_names(&s.text) {
                // `rig(...) { bone(...) }` is block syntax, checked by the fenced blocks evaluating below.
                if name == "rig" || name == "bone" || !checked.insert(name.clone()) {
                    continue;
                }
                if !dsl_name_exists(&name) {
                    missing.push(format!("{}:{}: `{name}(` in `{}`", s.file, s.line, s.text.trim()));
                }
            }
        }
    }
    assert!(
        checked.len() > 40,
        "found only {} names: is the span scanner broken?",
        checked.len()
    );
    assert!(
        missing.is_empty(),
        "the agent docs name DSL functions that do not exist:\n{}",
        missing.join("\n")
    );
}

#[test]
fn dsl_code_blocks_in_the_agent_docs_evaluate() {
    let blocks: Vec<Span> = AGENT_DOCS
        .iter()
        .flat_map(|f| spans(f))
        .filter(|s| s.lang.is_some() && is_dsl(s))
        .collect();
    assert!(!blocks.is_empty());
    for b in blocks {
        let e = eval_err(&b.text);
        assert!(
            e.is_empty(),
            "{}:{}: the DSL block fails: {e}\n{}",
            b.file,
            b.line,
            b.text
        );
    }
}

#[test]
fn listed_values_are_accepted() {
    let mut bad = Vec::new();
    let mut check = |what: &str, names: Vec<String>, src: &dyn Fn(&str) -> String, refusal: &dyn Fn(&str) -> String| {
        assert!(!names.is_empty(), "no {what} listed in SKILL.md");
        for n in names {
            let e = eval_err(&src(&n));
            if e.contains(&refusal(&n)) {
                bad.push(format!("{what} `{n}`: {e}"));
            }
        }
    };
    check(
        "env preset",
        listed_after("- `env("),
        &|n| format!("env(\"{n}\")"),
        &|n| format!("unknown env preset '{n}'"),
    );
    check(
        "expect kind",
        {
            let skill = repo_file("SKILL.md");
            let mut kinds: Vec<String> = skill
                .match_indices("expect(\"")
                .map(|(i, m)| skill[i + m.len()..].split('"').next().unwrap_or("").to_string())
                .collect();
            kinds.sort();
            kinds.dedup();
            kinds
        },
        &|n| format!("expect(\"{n}\")"),
        &|n| format!("unknown expect kind '{n}'"),
    );
    check(
        "light_rig role",
        vec!["key", "fill", "rim", "back", "top"]
            .into_iter()
            .map(String::from)
            .collect(),
        &|n| format!("b = box(1, 1, 1)\ncam(\"c\", pos=(0, -5, 1), target=(0, 0, 0))\nlight_rig(b, roles=\"{n}\")"),
        &|n| format!("unknown role '{n}'"),
    );
    // Easings fall back to the default silently, so check that each listed name selects its own curve:
    // a 10-frame move sampled at frame 3 must differ from the default for every name but the default's own.
    let pos_at = |ease: Option<&str>| -> String {
        let e = ease.map(|n| format!(", ease=\"{n}\"")).unwrap_or_default();
        let mut s = SceneSession::new();
        s.eval_script(
            &format!("timeline(fps=10, frames=10)\nb = box(1, 1, 1)\nanim(b, 0..10, move=(10, 0, 0){e})"),
            true,
        )
        .unwrap();
        let ev = neoblender_kernel::evaluate_frame(&s.scene, 3.0);
        format!("{:.6}", ev.object_aabb["b"].center().x)
    };
    let default = pos_at(None);
    for n in listed_after("- Easing:") {
        if n != "cubic_in_out" && pos_at(Some(&n)) == default {
            bad.push(format!(
                "easing `{n}` behaves like the default (an unknown name falls back silently)"
            ));
        }
    }
    // An unknown material name far from every preset is taken as a new custom material, not refused, so ask
    // the preset table directly.
    let presets = listed_after("- Presets:");
    assert!(presets.len() > 10, "no material presets listed in SKILL.md");
    for n in presets {
        if !neoblender_ir::Material::is_preset(&n) {
            bad.push(format!(
                "material preset `{n}` is not a preset (it would become a plain custom material)"
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "SKILL.md lists values the code rejects:\n{}",
        bad.join("\n")
    );
}

/// `tools/list` of the MCP server.
fn mcp_tools() -> Vec<Value> {
    let mut child = Command::new(CLI)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("start neoblender mcp");
    let req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{}}\n\
               {\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\",\"params\":{}}\n";
    child.stdin.take().unwrap().write_all(req.as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        let v: Value = serde_json::from_str(line).unwrap();
        if v["id"] == 2 {
            return v["result"]["tools"].as_array().unwrap().clone();
        }
    }
    panic!("no tools/list answer: {text}");
}

#[test]
fn every_mcp_name_in_the_agent_docs_exists() {
    let tools = mcp_tools();
    // tool -> argument -> allowed values (empty: any)
    let mut schema: BTreeMap<String, BTreeMap<String, Vec<String>>> = BTreeMap::new();
    for t in &tools {
        let props = t["inputSchema"]["properties"].as_object().cloned().unwrap_or_default();
        let args = props
            .iter()
            .map(|(k, p)| {
                let vals = p["enum"]
                    .as_array()
                    .map(|e| e.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                    .unwrap_or_default();
                (k.clone(), vals)
            })
            .collect();
        schema.insert(t["name"].as_str().unwrap().to_string(), args);
    }
    let mut bad = Vec::new();
    let mut pairs_seen = 0;
    for file in AGENT_DOCS {
        for (i, line) in repo_file(file).lines().enumerate() {
            if line.contains("ffprobe") {
                continue; // `nb_read_frames` there is an ffprobe field, not a tool
            }
            let tools_here: Vec<&str> = schema.keys().map(String::as_str).filter(|t| line.contains(t)).collect();
            for word in line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                if (word.starts_with("nb_") || word.starts_with("hb_")) && word.len() > 3 && !word.ends_with('_') {
                    let name = word.replacen("hb_", "nb_", 1);
                    if !schema.contains_key(&name) {
                        bad.push(format!("{file}:{}: no MCP tool `{word}`", i + 1));
                    }
                }
            }
            if tools_here.is_empty() {
                continue;
            }
            // `key: "value"` / `"key": "value"` / `"key": ...` inside the line's code spans.
            let parts: Vec<&str> = line.split('`').collect();
            for span in parts.iter().skip(1).step_by(2) {
                if span.trim_start().starts_with("neoblender") || span.contains("--") {
                    continue;
                }
                let mut rest: &str = span;
                while let Some(colon) = rest.find(':') {
                    let before = rest[..colon].trim_end().trim_end_matches('"');
                    let key: String = before
                        .chars()
                        .rev()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    let after = rest[colon + 1..].trim_start();
                    let value = after
                        .strip_prefix('"')
                        .and_then(|v| v.split('"').next())
                        .map(str::to_string);
                    rest = &rest[colon + 1..];
                    if key.is_empty() || key.chars().next().unwrap().is_ascii_digit() {
                        continue;
                    }
                    pairs_seen += 1;
                    let known: Vec<&Vec<String>> = tools_here.iter().filter_map(|t| schema[*t].get(&key)).collect();
                    if known.is_empty() {
                        bad.push(format!(
                            "{file}:{}: `{key}` is not an argument of {}",
                            i + 1,
                            tools_here.join(" / ")
                        ));
                    } else if let Some(v) = value {
                        if known.iter().all(|vals| !vals.is_empty() && !vals.contains(&v)) {
                            bad.push(format!("{file}:{}: `{key}: \"{v}\"` is not an allowed value", i + 1));
                        }
                    }
                }
            }
        }
    }
    assert!(
        pairs_seen > 10,
        "found only {pairs_seen} argument mentions: is the scanner broken?"
    );
    assert!(
        bad.is_empty(),
        "the agent docs name MCP tools or arguments that do not exist:\n{}",
        bad.join("\n")
    );
}

/// Characters of the compact `tools/list` JSON per o200k token, measured with tiktoken on the same JSON as
/// `bench/schema_tokens.py` prints. Re-measure there when the ratio drifts (it was 3795 chars : 1124 tokens).
const CHARS_PER_TOKEN: f64 = 3.376;

/// "about 1,100 schema tokens", "~1100 schema tokens", "约 1,100 个 schema token": every figure in the docs.
fn token_claims() -> Vec<(String, f64)> {
    let mut out = Vec::new();
    for file in ["README.md", "README.zh-CN.md", "llms.txt", "docs/ARCHITECTURE.md"] {
        let text = repo_file(file);
        for (i, line) in text.lines().enumerate() {
            let mut from = 0;
            while let Some(p) = line[from..].find("schema token") {
                let at = from + p;
                let head: String = line[..at]
                    .chars()
                    .rev()
                    .skip_while(|c| !c.is_ascii_digit())
                    .take_while(|c| c.is_ascii_digit() || *c == ',' || *c == '.')
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let n: f64 = head
                    .replace(',', "")
                    .parse()
                    .unwrap_or_else(|_| panic!("{file}:{}: no number before 'schema token'", i + 1));
                out.push((format!("{file}:{}", i + 1), n));
                from = at + 1;
            }
        }
    }
    out
}

#[test]
fn schema_token_figures_match_the_tool_list() {
    let chars = serde_json::to_string(&mcp_tools()).unwrap().chars().count() as f64;
    let measured = chars / CHARS_PER_TOKEN;
    let claims = token_claims();
    assert!(
        claims.len() >= 5,
        "expected the token figure in README (x2), README.zh-CN (x2), llms.txt, ARCHITECTURE: {claims:?}"
    );
    let off: Vec<String> = claims
        .iter()
        .filter(|(_, n)| (n - measured).abs() / measured > 0.05)
        .map(|(at, n)| format!("{at}: says {n}, the tool list is about {measured:.0} tokens"))
        .collect();
    assert!(
        off.is_empty(),
        "schema token figures are more than 5 % off:\n{}",
        off.join("\n")
    );
}
