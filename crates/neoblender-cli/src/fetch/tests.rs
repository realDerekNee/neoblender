//! The whole download flow without the network: a fake curl (a shell script answering from files) and a fixed
//! resolver; plus one `#[ignore]` live test.

use super::*;
use std::net::IpAddr;

const PUBLIC: &str = "93.184.215.14";

fn fake_resolve(host: &str) -> Vec<IpAddr> {
    match host {
        "internal.example" => vec!["10.0.0.7".parse().unwrap()],
        "rebind.example" => vec![PUBLIC.parse().unwrap(), "127.0.0.1".parse().unwrap()],
        _ => vec![PUBLIC.parse().unwrap()],
    }
}

fn list(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = match std::fs::read_dir(dir) {
        Ok(rd) => rd
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect(),
        Err(_) => return Vec::new(),
    };
    v.sort();
    v
}

const HDR: &[u8] = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n\x02\x02\x00\x01\xff";

fn ok(body: &[u8]) -> (Vec<u8>, String) {
    let mut v = format!("HTTP/2 200 \r\ncontent-length: {}\r\n\r\n", body.len()).into_bytes();
    v.extend_from_slice(body);
    (v, format!("nbfetch-done 200 {} {PUBLIC}\n", body.len()))
}

fn redirect(to: &str) -> (Vec<u8>, String) {
    (
        format!("HTTP/1.1 302 Found\r\nLocation: {to}\r\n\r\n").into_bytes(),
        String::new(),
    )
}

#[cfg(unix)]
struct Env {
    base: PathBuf,
    fake: PathBuf,
    net: Network,
}

#[cfg(unix)]
impl Env {
    fn new(tag: &str) -> Env {
        let base = save::tests::scratch(tag);
        let fake = base.join("fake");
        std::fs::create_dir(&fake).unwrap();
        let curl = transfer::tests::fake_curl(&fake);
        Env {
            base,
            fake,
            net: Network::Fake {
                curl,
                resolve: fake_resolve,
            },
        }
    }

    fn serve(&self, key: &str, (out, err): (Vec<u8>, String)) {
        std::fs::write(self.fake.join(format!("{key}.out")), out).unwrap();
        std::fs::write(self.fake.join(format!("{key}.err")), err).unwrap();
    }

    fn get(&self, url: &str, kind: Kind, dir: &Path, opts: &Options) -> Result<Downloaded, Refusal> {
        download_with(url, kind, dir, opts, &self.net)
    }

    fn curl_calls(&self) -> usize {
        std::fs::read_to_string(self.fake.join("args.log")).map_or(0, |s| s.lines().count())
    }
}

#[cfg(unix)]
impl Drop for Env {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

#[cfg(unix)]
#[test]
fn saves_under_a_safe_name_with_checksum_and_never_overwrites() {
    let env = Env::new("e2e-ok");
    env.serve("sky_1k.hdr", ok(HDR));
    let dir = env.base.join("assets").join("downloads");
    let d = env
        .get(
            "https://dl.example.org/x/sky_1k.hdr",
            Kind::Hdri,
            &dir,
            &Options::default(),
        )
        .unwrap();
    assert_eq!(d.path, dir.join("sky_1k.hdr"));
    assert_eq!(std::fs::read(&d.path).unwrap(), HDR);
    assert_eq!((d.bytes, d.format, d.redirects), (HDR.len() as u64, Format::Hdr, 0));
    assert_eq!(d.final_host, "dl.example.org");
    let mut h = sha256::Sha256::new();
    h.update(HDR);
    assert_eq!(d.sha256, sha256::hex(&h.finish()));
    // Again: a numbered name; with a caller's name: that name, the extension still from the bytes.
    let d2 = env
        .get(
            "https://dl.example.org/x/sky_1k.hdr",
            Kind::Image,
            &dir,
            &Options::default(),
        )
        .unwrap();
    assert_eq!(d2.path, dir.join("sky_1k (2).hdr"));
    let named = Options {
        name: Some("../My Sky.exe".into()),
        ..Options::default()
    };
    let d3 = env
        .get("https://dl.example.org/x/sky_1k.hdr", Kind::Other, &dir, &named)
        .unwrap();
    assert_eq!(d3.path, dir.join("My Sky.hdr"));
    assert_eq!(list(&dir), ["My Sky.hdr", "sky_1k (2).hdr", "sky_1k.hdr"]);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&d.path).unwrap().permissions().mode() & 0o111, 0);
    }
}

#[cfg(unix)]
#[test]
fn redirects_are_followed_checked_and_named_after_the_original_url() {
    let env = Env::new("e2e-redirect");
    let gltf = br#"{"asset": {"version": "2.0"}, "scenes": [{"nodes": []}]}"#;
    env.serve("apple.gltf", redirect("https://cdn.example.net/files/apple_1k.gltf"));
    env.serve("apple_1k.gltf", ok(gltf));
    let dir = env.base.join("dl");
    let d = env
        .get(
            "https://dl.example.org/get/apple.gltf",
            Kind::Model,
            &dir,
            &Options::default(),
        )
        .unwrap();
    assert_eq!(d.path, dir.join("apple.gltf"));
    assert_eq!(
        (d.format, d.redirects, d.final_host.as_str()),
        (Format::Gltf, 1, "cdn.example.net")
    );
    let log = std::fs::read_to_string(env.fake.join("args.log")).unwrap();
    assert!(
        log.contains("--url https://cdn.example.net/files/apple_1k.gltf"),
        "{log}"
    );
}

#[cfg(unix)]
#[test]
fn refusals_leave_nothing_behind() {
    let env = Env::new("e2e-refuse");
    let dir = env.base.join("assets").join("downloads");
    env.serve("leak.png", redirect("https://internal.example/secret.png"));
    env.serve("rebind.png", redirect("https://rebind.example/a.png"));
    env.serve("plain.png", redirect("http://cdn.example.net/a.png"));
    env.serve("port.png", redirect("https://cdn.example.net:8080/a.png"));
    env.serve("loop", redirect("/again/loop"));
    env.serve(
        "tex.jpg",
        ok(b"<!DOCTYPE html><html><head><title>Sign in</title></head></html>"),
    );
    env.serve("tool.png", ok(b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0"));
    env.serve(
        "gone.png",
        (
            b"HTTP/1.1 404 Not Found\r\ncontent-length: 9\r\n\r\nnot found".to_vec(),
            String::new(),
        ),
    );
    env.serve(
        "big.exr",
        (
            b"HTTP/1.1 200 OK\r\ncontent-length: 5000\r\n\r\nv/1\x01".to_vec(),
            String::new(),
        ),
    );
    let small = Options {
        max_bytes: 1000,
        ..Options::default()
    };
    for (url, kind, opts, code) in [
        (
            "https://dl.example.org/leak.png",
            Kind::Image,
            Options::default(),
            "address_private",
        ),
        (
            "https://dl.example.org/rebind.png",
            Kind::Image,
            Options::default(),
            "address_private",
        ),
        (
            "https://dl.example.org/plain.png",
            Kind::Image,
            Options::default(),
            "redirect_not_https",
        ),
        (
            "https://dl.example.org/port.png",
            Kind::Image,
            Options::default(),
            "redirect_port",
        ),
        (
            "https://dl.example.org/loop",
            Kind::Other,
            Options::default(),
            "too_many_redirects",
        ),
        (
            "https://dl.example.org/tex.jpg",
            Kind::Texture,
            Options::default(),
            "wrong_type",
        ),
        (
            "https://dl.example.org/tool.png",
            Kind::Other,
            Options::default(),
            "executable",
        ),
        (
            "https://dl.example.org/gone.png",
            Kind::Image,
            Options::default(),
            "http_404",
        ),
        ("https://dl.example.org/big.exr", Kind::Hdri, small, "too_large"),
    ] {
        let r = env.get(url, kind, &dir, &opts).unwrap_err();
        assert_eq!(r.code, code, "{url}: {}", r.message);
        assert!(!env.base.join("assets").exists(), "{url} left {:?}", list(&dir));
    }
    // The loop stopped after 5 redirects (6 requests).
    let loops = std::fs::read_to_string(env.fake.join("args.log"))
        .unwrap()
        .lines()
        .filter(|l| l.ends_with("loop"))
        .count();
    assert_eq!(loops, 1 + MAX_REDIRECTS);
}

#[cfg(unix)]
#[test]
fn refused_before_any_network() {
    let env = Env::new("e2e-early");
    let dir = env.base.join("dl");
    for (url, code) in [
        ("http://dl.example.org/a.png", "scheme"),
        ("https://user:pw@dl.example.org/a.png", "userinfo"),
        ("https://127.0.0.1/a.png", "address_private"),
        ("https://169.254.169.254/latest/meta-data/", "address_private"),
        ("https://[::ffff:10.0.0.1]/a.png", "address_private"),
        ("https://internal.example/a.png", "address_private"),
    ] {
        let r = env.get(url, Kind::Image, &dir, &Options::default()).unwrap_err();
        assert_eq!(r.code, code, "{url}");
    }
    let long = format!("https://dl.example.org/{}", "a".repeat(3000));
    assert_eq!(
        env.get(&long, Kind::Image, &dir, &Options::default()).unwrap_err().code,
        "url_too_long"
    );
    // A symlinked target folder.
    let real = env.base.join("real");
    std::fs::create_dir(&real).unwrap();
    std::os::unix::fs::symlink(&real, env.base.join("link")).unwrap();
    env.serve("a.png", ok(b"\x89PNG\r\n\x1a\n...."));
    assert_eq!(
        env.get(
            "https://dl.example.org/a.png",
            Kind::Image,
            &env.base.join("link"),
            &Options::default()
        )
        .unwrap_err()
        .code,
        "folder_symlink"
    );
    assert_eq!(env.curl_calls(), 0, "nothing reached curl");
    assert!(!dir.exists() && list(&real).is_empty());
}

/// Live: one small real file over the internet (run with `cargo test -- --ignored live_`).
#[test]
#[ignore = "needs the network"]
fn live_download_of_a_small_public_file() {
    let dir = std::env::temp_dir().join(format!("nbfetch-live-{}", std::process::id()));
    let d = download(
        "https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/food_apple_01/food_apple_01_1k.gltf",
        Kind::Model,
        &dir,
        &Options::default(),
    )
    .unwrap();
    assert_eq!(d.format, Format::Gltf);
    assert!(d.path.ends_with("food_apple_01_1k.gltf") && d.bytes > 100);
    let html = download("https://example.com/", Kind::Texture, &dir, &Options::default()).unwrap_err();
    assert_eq!(html.code, "wrong_type");
    std::fs::remove_dir_all(&dir).unwrap();
}
