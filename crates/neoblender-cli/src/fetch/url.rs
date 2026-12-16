//! Strict `https` URL parsing and the redirect policy. Deliberately small: anything unusual is refused rather
//! than interpreted, and curl is handed a URL rebuilt from the parsed parts, so it cannot read a different host
//! out of the same string.

use super::{Refusal, MAX_REDIRECTS};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// Longest accepted URL, in bytes.
pub(crate) const MAX_URL_BYTES: usize = 2048;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Host {
    /// Lower-case DNS name.
    Name(String),
    V4(Ipv4Addr),
    V6(Ipv6Addr),
}

impl Host {
    pub(crate) fn ip(&self) -> Option<IpAddr> {
        match self {
            Host::Name(_) => None,
            Host::V4(a) => Some(IpAddr::V4(*a)),
            Host::V6(a) => Some(IpAddr::V6(*a)),
        }
    }
}

impl fmt::Display for Host {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Host::Name(n) => f.write_str(n),
            Host::V4(a) => write!(f, "{a}"),
            Host::V6(a) => write!(f, "{a}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HttpsUrl {
    pub host: Host,
    /// Effective port (443 unless the URL names one).
    pub port: u16,
    /// Path and query, starting with `/`; no fragment.
    pub path_query: String,
}

impl HttpsUrl {
    /// The URL as handed to curl: rebuilt from the parsed parts.
    pub(crate) fn as_string(&self) -> String {
        let host = match &self.host {
            Host::V6(a) => format!("[{a}]"),
            h => h.to_string(),
        };
        if self.port == 443 {
            format!("https://{host}{}", self.path_query)
        } else {
            format!("https://{host}:{}{}", self.port, self.path_query)
        }
    }

    /// The last path segment, percent-decoded (a name hint only).
    pub(crate) fn last_segment(&self) -> Option<String> {
        let path = self.path_query.split('?').next().unwrap_or("");
        let seg = path.rsplit('/').find(|s| !s.is_empty())?;
        Some(percent_decode(seg))
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h << 4 | l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// RFC 3986 characters allowed anywhere in a URL (with `%` only as the start of a `%XX` escape).
fn url_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || b"-._~:/?#[]@!$&'()*+,;=%".contains(&c)
}

fn has_scheme(s: &str) -> Option<&str> {
    let colon = s.find(':')?;
    let scheme = &s[..colon];
    let mut chars = scheme.bytes();
    let first = chars.next()?;
    (first.is_ascii_alphabetic() && chars.all(|c| c.is_ascii_alphanumeric() || b"+.-".contains(&c))).then_some(scheme)
}

fn bad(msg: impl Into<String>) -> Refusal {
    Refusal::new("url", msg)
}

/// Parse an `https` URL: at most 2,048 bytes, a host, no user name or password, nothing outside RFC 3986.
pub(crate) fn parse(url: &str) -> Result<HttpsUrl, Refusal> {
    if url.len() > MAX_URL_BYTES {
        return Err(Refusal::new(
            "url_too_long",
            format!("the URL is {} bytes; at most {MAX_URL_BYTES} are accepted", url.len()),
        ));
    }
    match has_scheme(url) {
        Some(s) if s.eq_ignore_ascii_case("https") => {}
        Some(s) => {
            return Err(Refusal::new(
                "scheme",
                format!("only https:// URLs can be fetched, not {}:", s.to_ascii_lowercase()),
            ))
        }
        None => {
            return Err(Refusal::new(
                "scheme",
                "not an absolute URL; only https:// URLs can be fetched",
            ))
        }
    }
    let bytes = url.as_bytes();
    for (i, &c) in bytes.iter().enumerate() {
        if !url_char(c) {
            let shown = url[i..]
                .chars()
                .next()
                .map(|ch| ch.escape_default().to_string())
                .unwrap_or_default();
            return Err(bad(format!(
                "the URL contains '{shown}' at byte {i}; percent-encode spaces, non-ASCII and other special characters"
            )));
        }
        if c == b'%' && !(i + 2 < bytes.len() && hex(bytes[i + 1]).is_some() && hex(bytes[i + 2]).is_some()) {
            return Err(bad(format!("a '%' at byte {i} does not start a %XX escape")));
        }
    }
    let rest = url[6..]
        .strip_prefix("//")
        .ok_or_else(|| bad("expected https:// followed by a host"))?;
    let rest = rest.split('#').next().unwrap_or("");
    let auth_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let (authority, path_query) = rest.split_at(auth_end);
    if authority.contains('@') {
        return Err(Refusal::new(
            "userinfo",
            "the URL carries a user name or password (user@host); those are refused",
        ));
    }
    let (host_part, port) = split_port(authority)?;
    let host = parse_host(host_part)?;
    let path_query = match path_query.chars().next() {
        None => "/".to_string(),
        Some('?') => format!("/{path_query}"),
        _ => path_query.to_string(),
    };
    if path_query.contains(['[', ']']) {
        return Err(bad(
            "'[' and ']' are only allowed around an IPv6 address; percent-encode them in the path",
        ));
    }
    Ok(HttpsUrl {
        host,
        port: port.unwrap_or(443),
        path_query,
    })
}

fn split_port(authority: &str) -> Result<(&str, Option<u16>), Refusal> {
    let (host, port) = if authority.starts_with('[') {
        let close = authority.find(']').ok_or_else(|| bad("unclosed '[' in the host"))?;
        let after = &authority[close + 1..];
        match after.strip_prefix(':') {
            Some(p) => (&authority[..=close], Some(p)),
            None if after.is_empty() => (authority, None),
            None => return Err(bad("unexpected characters after the IPv6 address")),
        }
    } else {
        match authority.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (authority, None),
        }
    };
    let port = match port {
        None => None,
        Some(p) => {
            let n: u32 = (!p.is_empty() && p.len() <= 5 && p.bytes().all(|c| c.is_ascii_digit()))
                .then(|| p.parse().ok())
                .flatten()
                .ok_or_else(|| bad(format!("invalid port '{p}'")))?;
            if n == 0 || n > 65535 {
                return Err(bad(format!("invalid port '{p}'")));
            }
            Some(n as u16)
        }
    };
    Ok((host, port))
}

fn parse_host(h: &str) -> Result<Host, Refusal> {
    if h.is_empty() {
        return Err(bad("the URL has no host"));
    }
    if let Some(inner) = h.strip_prefix('[') {
        let inner = inner.strip_suffix(']').ok_or_else(|| bad("unclosed '[' in the host"))?;
        if inner.contains('%') {
            return Err(bad("IPv6 zone identifiers are not accepted"));
        }
        let a: Ipv6Addr = inner
            .parse()
            .map_err(|_| bad(format!("'{inner}' is not an IPv6 address")))?;
        return Ok(Host::V6(a));
    }
    let lower = h.to_ascii_lowercase();
    if lower.contains('%') {
        return Err(bad(
            "percent-encoded host names are not accepted; give the name in plain ASCII (punycode)",
        ));
    }
    if lower.ends_with('.') {
        return Err(bad("host names ending in '.' are not accepted"));
    }
    if lower.len() > 253 {
        return Err(bad("the host name is longer than 253 characters"));
    }
    let labels: Vec<&str> = lower.split('.').collect();
    for l in &labels {
        if l.is_empty() || l.len() > 63 || !l.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_') {
            return Err(bad(format!("'{h}' is not a valid host name")));
        }
    }
    // A last label that is a number means an IPv4 address (as browsers read it); only the plain dotted quad is
    // accepted, never forms like 127.1, 0x7f.0.0.1 or 2130706433.
    let last = labels[labels.len() - 1];
    if last.bytes().all(|c| c.is_ascii_digit()) || last.starts_with("0x") {
        let quad = labels.len() == 4
            && labels.iter().all(|l| {
                l.len() <= 3 && l.bytes().all(|c| c.is_ascii_digit()) && (l.len() == 1 || !l.starts_with('0'))
            });
        return match (quad, lower.parse::<Ipv4Addr>()) {
            (true, Ok(a)) => Ok(Host::V4(a)),
            _ => Err(bad(format!(
                "'{h}' is an unusual IPv4 form; write the address as four decimal numbers (a.b.c.d)"
            ))),
        };
    }
    Ok(Host::Name(lower))
}

/// RFC 3986 section 5.2.4.
fn remove_dot_segments(path: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    let segs: Vec<&str> = path.split('/').collect();
    for (i, seg) in segs.iter().enumerate() {
        let last = i + 1 == segs.len();
        match *seg {
            "." => {
                if last {
                    out.push("");
                }
            }
            ".." => {
                if out.len() > 1 {
                    out.pop();
                }
                if last {
                    out.push("");
                }
            }
            s => out.push(s),
        }
    }
    let joined = out.join("/");
    if joined.starts_with('/') {
        joined
    } else {
        format!("/{joined}")
    }
}

/// Resolve a `Location` value against the URL that returned it. Characters a URL may not contain (spaces,
/// non-ASCII, backslashes) are percent-encoded first, as browsers do; a backslash therefore stays a path
/// character and never turns into a host separator.
pub(crate) fn resolve_location(base: &HttpsUrl, location: &str) -> Result<HttpsUrl, Refusal> {
    let loc = location.trim();
    if loc.is_empty() {
        return Err(Refusal::new("redirect_invalid", "the redirect has an empty Location"));
    }
    let mut enc = String::with_capacity(loc.len());
    for &c in loc.as_bytes() {
        if url_char(c) && c != b'%' {
            enc.push(c as char);
        } else if c == b'%' {
            enc.push('%'); // validated by parse(): must start a %XX escape
        } else {
            enc.push_str(&format!("%{c:02X}"));
        }
    }
    let enc = enc.split('#').next().unwrap_or("").to_string();
    let origin = {
        let mut o = base.clone();
        o.path_query.clear();
        o.as_string()
    };
    let target = if let Some(scheme) = has_scheme(&enc) {
        if !scheme.eq_ignore_ascii_case("https") {
            return Err(Refusal::new(
                "redirect_not_https",
                format!(
                    "the server redirected to a {}: URL; only https redirects are followed",
                    scheme.to_ascii_lowercase()
                ),
            ));
        }
        enc
    } else if enc.starts_with("//") {
        format!("https:{enc}")
    } else if enc.is_empty() {
        base.as_string()
    } else {
        let (base_path, _) = base.path_query.split_once('?').unwrap_or((&base.path_query, ""));
        let (path, query) = match enc.split_once('?') {
            Some((p, q)) => (p.to_string(), Some(q)),
            None => (enc.clone(), None),
        };
        let merged = if path.is_empty() {
            base_path.to_string()
        } else if path.starts_with('/') {
            path
        } else {
            let dir = &base_path[..base_path.rfind('/').map_or(0, |i| i + 1)];
            format!("{dir}{path}")
        };
        let mut t = format!("{origin}{}", remove_dot_segments(&merged));
        if let Some(q) = query {
            t.push('?');
            t.push_str(q);
        }
        t
    };
    parse(&target).map_err(|r| match r.code.as_str() {
        "scheme" => Refusal::new("redirect_not_https", r.message),
        _ => Refusal::new("redirect_invalid", format!("redirect target refused: {}", r.message)),
    })
}

/// The redirect policy as one pure function: given the original URL, the URL that answered with `status` and its
/// `Location`, and how many redirects were already followed, return the next URL or the refusal.
/// Only 301/302/303/307/308 are followed, at most [`MAX_REDIRECTS`] times, only to https, and only to port 443
/// or the port the original URL named.
pub(crate) fn next_hop(
    original: &HttpsUrl,
    current: &HttpsUrl,
    status: u16,
    location: Option<&str>,
    redirects_done: usize,
) -> Result<HttpsUrl, Refusal> {
    if !matches!(status, 301 | 302 | 303 | 307 | 308) {
        return Err(Refusal::new(
            format!("http_{status}"),
            format!("the server answered HTTP {status}"),
        ));
    }
    if redirects_done >= MAX_REDIRECTS {
        return Err(Refusal::new(
            "too_many_redirects",
            format!("more than {MAX_REDIRECTS} redirects"),
        ));
    }
    let loc = location.ok_or_else(|| Refusal::new("redirect_invalid", format!("HTTP {status} without a Location")))?;
    let next = resolve_location(current, loc)?;
    if next.port != 443 && next.port != original.port {
        return Err(Refusal::new(
            "redirect_port",
            format!(
                "the server redirected to port {}; redirects may only use port 443{}",
                next.port,
                if original.port == 443 {
                    String::new()
                } else {
                    format!(" or {}", original.port)
                }
            ),
        ));
    }
    Ok(next)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(r: Result<HttpsUrl, Refusal>) -> String {
        r.map(|u| format!("ok {}", u.as_string())).unwrap_or_else(|e| e.code)
    }

    #[test]
    fn accepts_plain_https_urls_and_rebuilds_them() {
        let u = parse("HTTPS://Dl.PolyHaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr#frag").unwrap();
        assert_eq!(u.host, Host::Name("dl.polyhaven.org".into()));
        assert_eq!(u.port, 443);
        assert_eq!(
            u.as_string(),
            "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/studio_small_09_1k.hdr"
        );
        assert_eq!(u.last_segment().as_deref(), Some("studio_small_09_1k.hdr"));
        assert_eq!(code(parse("https://example.com")), "ok https://example.com/");
        assert_eq!(code(parse("https://example.com?x=1")), "ok https://example.com/?x=1");
        assert_eq!(
            code(parse("https://example.com:8443/a")),
            "ok https://example.com:8443/a"
        );
        assert_eq!(code(parse("https://example.com:443/a")), "ok https://example.com/a");
        assert_eq!(code(parse("https://93.184.215.14/x")), "ok https://93.184.215.14/x");
        assert_eq!(
            code(parse("https://[2606:4700::1]:8443/x")),
            "ok https://[2606:4700::1]:8443/x"
        );
        let u = parse("https://e.com/a%20b/c%E2%9C%93.png?sig=1").unwrap();
        assert_eq!(u.last_segment().as_deref(), Some("c\u{2713}.png"));
    }

    #[test]
    fn refuses_other_schemes_userinfo_and_long_urls() {
        for u in [
            "http://example.com/a.png",
            "ftp://example.com/a",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,hi",
            "example.com/a.png",
            "//example.com/a",
            "",
        ] {
            assert_eq!(code(parse(u)), "scheme", "{u}");
        }
        for u in [
            "https://user@example.com/a",
            "https://user:pw@example.com/a",
            "https://:pw@example.com/a",
            "https://example.com@127.0.0.1/a",
        ] {
            assert_eq!(code(parse(u)), "userinfo", "{u}");
        }
        let long = format!("https://example.com/{}", "a".repeat(MAX_URL_BYTES));
        assert_eq!(code(parse(&long)), "url_too_long");
        let exact = format!("https://example.com/{}", "a".repeat(MAX_URL_BYTES - 20));
        assert_eq!(exact.len(), MAX_URL_BYTES);
        assert!(parse(&exact).is_ok());
    }

    #[test]
    fn refuses_malformed_and_ambiguous_urls() {
        for u in [
            "https://",
            "https:///path",
            "https:example.com",
            "https://exa mple.com/",
            "https://example.com/a b",
            "https://example.com\\@evil.com/",
            "https://example.com/\u{e9}",
            "https://example.com/%zz",
            "https://example.com/%4",
            "https://example.com:/a",
            "https://example.com:0/a",
            "https://example.com:65536/a",
            "https://example.com:+443/a",
            "https://example.com:44a/a",
            "https://a:1:2/",
            "https://[::1/",
            "https://[fe80::1%25en0]/",
            "https://[not-v6]/",
            "https://exa%6Dple.com/",
            "https://example.com./",
            "https://-..com/",
            "https://a..b/",
            "https://127.1/",
            "https://2130706433/",
            "https://0x7f.0.0.1/",
            "https://0177.0.0.1/",
            "https://127.0.0.01/",
            "https://256.1.1.1/",
            "https://1.2.3.4.5/",
            "https://example.com/a[1]/",
            "https://example.com/\"/",
            "https://example.com/{a}",
            "https://example.com/a\r\nHost: evil",
        ] {
            assert_eq!(code(parse(u)), "url", "{u}");
        }
    }

    #[test]
    fn relative_and_absolute_locations_resolve_like_a_browser() {
        let base = parse("https://cdn.example.com:8443/a/b/c.png?x=1").unwrap();
        let r = |l: &str| code(resolve_location(&base, l));
        assert_eq!(
            r("https://other.example.org/z.png"),
            "ok https://other.example.org/z.png"
        );
        assert_eq!(r("//other.example.org/z"), "ok https://other.example.org/z");
        assert_eq!(r("/root.png"), "ok https://cdn.example.com:8443/root.png");
        assert_eq!(r("d.png"), "ok https://cdn.example.com:8443/a/b/d.png");
        assert_eq!(r("../d.png"), "ok https://cdn.example.com:8443/a/d.png");
        assert_eq!(r("../../../../d.png"), "ok https://cdn.example.com:8443/d.png");
        assert_eq!(
            r("./e/./f.png?q=2#frag"),
            "ok https://cdn.example.com:8443/a/b/e/f.png?q=2"
        );
        assert_eq!(r("?y=2"), "ok https://cdn.example.com:8443/a/b/c.png?y=2");
        assert_eq!(r("/a b/\u{e9}.png"), "ok https://cdn.example.com:8443/a%20b/%C3%A9.png");
        // A backslash is a path character here, never "//host".
        assert_eq!(r("/\\evil.com/x"), "ok https://cdn.example.com:8443/%5Cevil.com/x");
        assert_eq!(r("http://cdn.example.com/c.png"), "redirect_not_https");
        assert_eq!(r("HTTP://x.com/"), "redirect_not_https");
        assert_eq!(r("file:///etc/passwd"), "redirect_not_https");
        assert_eq!(r("https://u:p@x.com/"), "redirect_invalid");
        assert_eq!(r(""), "redirect_invalid");
    }

    #[test]
    fn redirect_policy() {
        let orig = parse("https://example.com/a.png").unwrap();
        let orig_port = parse("https://example.com:8443/a.png").unwrap();
        let hop = |o: &HttpsUrl, status: u16, loc: Option<&str>, n: usize| code(next_hop(o, o, status, loc, n));
        for s in [301, 302, 303, 307, 308] {
            assert_eq!(
                hop(&orig, s, Some("https://cdn.example.net/a.png"), 0),
                "ok https://cdn.example.net/a.png"
            );
        }
        assert_eq!(hop(&orig, 300, Some("/b"), 0), "http_300");
        assert_eq!(hop(&orig, 304, Some("/b"), 0), "http_304");
        assert_eq!(hop(&orig, 302, None, 0), "redirect_invalid");
        assert_eq!(
            hop(&orig, 302, Some("http://cdn.example.net/a.png"), 0),
            "redirect_not_https"
        );
        assert_eq!(
            hop(&orig, 302, Some("/b"), MAX_REDIRECTS - 1),
            "ok https://example.com/b"
        );
        assert_eq!(hop(&orig, 302, Some("/b"), MAX_REDIRECTS), "too_many_redirects");
        // Ports: 443, or the port the original URL named.
        assert_eq!(
            hop(&orig, 302, Some("https://cdn.example.net:8443/a"), 0),
            "redirect_port"
        );
        assert_eq!(
            hop(&orig_port, 302, Some("https://cdn.example.net:8443/a"), 0),
            "ok https://cdn.example.net:8443/a"
        );
        assert_eq!(
            hop(&orig_port, 302, Some("https://cdn.example.net/a"), 0),
            "ok https://cdn.example.net/a"
        );
        assert_eq!(
            hop(&orig_port, 302, Some("https://cdn.example.net:9443/a"), 0),
            "redirect_port"
        );
        // A relative redirect keeps the current port, which is allowed.
        assert_eq!(hop(&orig_port, 302, Some("/b"), 0), "ok https://example.com:8443/b");
    }
}
