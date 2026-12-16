//! Public-address check: the host is resolved once, every answer must be a public unicast address, and the
//! transfer then connects to exactly those checked addresses (see `transfer`), so a second DNS answer (DNS
//! rebinding) never reaches the connection.

use super::url::Host;
use super::Refusal;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::time::Duration;

/// Why an address is not public. `None` from [`classify`] means public.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Unspecified,
    Loopback,
    /// RFC 1918.
    Private,
    /// 169.254/16 (incl. cloud metadata at 169.254.169.254) and fe80::/10.
    LinkLocal,
    /// 100.64/10 (carrier-grade NAT).
    Shared,
    Multicast,
    /// fc00::/7.
    UniqueLocal,
    /// Documentation, benchmarking, protocol assignments, "this network", 240/4, broadcast, unallocated IPv6.
    Reserved,
}

impl Class {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Class::Unspecified => "unspecified",
            Class::Loopback => "loopback",
            Class::Private => "private (RFC 1918)",
            Class::LinkLocal => "link-local",
            Class::Shared => "shared / carrier-grade NAT",
            Class::Multicast => "multicast",
            Class::UniqueLocal => "unique-local",
            Class::Reserved => "reserved",
        }
    }
}

fn in_v4(a: Ipv4Addr, net: [u8; 4], len: u32) -> bool {
    let mask = if len == 0 { 0 } else { u32::MAX << (32 - len) };
    u32::from(a) & mask == u32::from(Ipv4Addr::from(net)) & mask
}

fn in_v6(a: Ipv6Addr, net: [u16; 8], len: u32) -> bool {
    let mask = if len == 0 { 0 } else { u128::MAX << (128 - len) };
    u128::from(a) & mask == u128::from(Ipv6Addr::from(net)) & mask
}

pub(crate) fn classify_v4(a: Ipv4Addr) -> Option<Class> {
    const TABLE: &[([u8; 4], u32, Class)] = &[
        ([0, 0, 0, 0], 32, Class::Unspecified),
        ([0, 0, 0, 0], 8, Class::Reserved), // "this network"
        ([10, 0, 0, 0], 8, Class::Private),
        ([100, 64, 0, 0], 10, Class::Shared),
        ([127, 0, 0, 0], 8, Class::Loopback),
        ([169, 254, 0, 0], 16, Class::LinkLocal),
        ([172, 16, 0, 0], 12, Class::Private),
        ([192, 0, 0, 0], 24, Class::Reserved),   // IETF protocol assignments
        ([192, 0, 2, 0], 24, Class::Reserved),   // TEST-NET-1
        ([192, 88, 99, 0], 24, Class::Reserved), // 6to4 relay anycast
        ([192, 168, 0, 0], 16, Class::Private),
        ([198, 18, 0, 0], 15, Class::Reserved),   // benchmarking
        ([198, 51, 100, 0], 24, Class::Reserved), // TEST-NET-2
        ([203, 0, 113, 0], 24, Class::Reserved),  // TEST-NET-3
        ([224, 0, 0, 0], 4, Class::Multicast),
        ([240, 0, 0, 0], 4, Class::Reserved), // incl. 255.255.255.255
    ];
    TABLE.iter().find(|(net, len, _)| in_v4(a, *net, *len)).map(|t| t.2)
}

/// The IPv4 address an IPv6 address carries (mapped, NAT64 well-known prefix, 6to4), if any.
pub(crate) fn carried_v4(a: Ipv6Addr) -> Option<Ipv4Addr> {
    let s = a.segments();
    let low = Ipv4Addr::new((s[6] >> 8) as u8, s[6] as u8, (s[7] >> 8) as u8, s[7] as u8);
    if in_v6(a, [0, 0, 0, 0, 0, 0xffff, 0, 0], 96) || in_v6(a, [0x64, 0xff9b, 0, 0, 0, 0, 0, 0], 96) {
        Some(low)
    } else if s[0] == 0x2002 {
        Some(Ipv4Addr::new(
            (s[1] >> 8) as u8,
            s[1] as u8,
            (s[2] >> 8) as u8,
            s[2] as u8,
        ))
    } else {
        None
    }
}

pub(crate) fn classify_v6(a: Ipv6Addr) -> Option<Class> {
    if a.is_unspecified() {
        return Some(Class::Unspecified);
    }
    if a == Ipv6Addr::LOCALHOST {
        return Some(Class::Loopback);
    }
    if let Some(v4) = carried_v4(a) {
        return classify_v4(v4);
    }
    const TABLE: &[([u16; 8], u32, Class)] = &[
        ([0xfe80, 0, 0, 0, 0, 0, 0, 0], 10, Class::LinkLocal),
        ([0xfc00, 0, 0, 0, 0, 0, 0, 0], 7, Class::UniqueLocal),
        ([0xff00, 0, 0, 0, 0, 0, 0, 0], 8, Class::Multicast),
        ([0xfec0, 0, 0, 0, 0, 0, 0, 0], 10, Class::Reserved), // deprecated site-local
        ([0x2001, 0, 0, 0, 0, 0, 0, 0], 23, Class::Reserved), // IETF protocol assignments, Teredo
        ([0x2001, 0x0db8, 0, 0, 0, 0, 0, 0], 32, Class::Reserved), // documentation
        ([0x3fff, 0, 0, 0, 0, 0, 0, 0], 20, Class::Reserved), // documentation (RFC 9637)
    ];
    if let Some(t) = TABLE.iter().find(|(net, len, _)| in_v6(a, *net, *len)) {
        return Some(t.2);
    }
    // Only 2000::/3 is allocated global unicast; everything else (::/8 incl. IPv4-compatible, 64:ff9b:1::/48,
    // 100::/64 discard, 5f00::/16 ...) is not a public host.
    if !in_v6(a, [0x2000, 0, 0, 0, 0, 0, 0, 0], 3) {
        return Some(Class::Reserved);
    }
    None
}

pub(crate) fn classify(a: IpAddr) -> Option<Class> {
    match a {
        IpAddr::V4(v4) => classify_v4(v4),
        IpAddr::V6(v6) => classify_v6(v6),
    }
}

/// Check every answer for `host`; refuse if any is not public. Returns the answers, de-duplicated, in order.
pub(crate) fn check_answers(host: &str, answers: &[IpAddr]) -> Result<Vec<IpAddr>, Refusal> {
    if answers.is_empty() {
        return Err(Refusal::new(
            "offline",
            format!("could not resolve '{host}' (offline, or no such name)"),
        ));
    }
    let mut out: Vec<IpAddr> = Vec::new();
    for &a in answers {
        if let Some(class) = classify(a) {
            let carried = match a {
                IpAddr::V6(v6) => carried_v4(v6).map(|v4| format!(", IPv4 {v4} carried in IPv6")),
                IpAddr::V4(_) => None,
            }
            .unwrap_or_default();
            let what = if host == a.to_string() {
                format!("{a} is a {} address{carried}", class.label())
            } else {
                format!("'{host}' resolves to {a}, a {} address{carried}", class.label())
            };
            return Err(Refusal::new(
                "address_private",
                format!("{what}; only public internet hosts can be fetched"),
            ));
        }
        if !out.contains(&a) {
            out.push(a);
        }
    }
    Ok(out)
}

/// Resolve `host` once (with a time limit) and check every answer. An IP literal is checked as written.
pub(crate) fn resolve_checked(host: &Host, port: u16, timeout: Duration) -> Result<Vec<IpAddr>, Refusal> {
    let name = match host {
        Host::Name(n) => n.clone(),
        other => {
            let ip = other.ip().into_iter().collect::<Vec<_>>();
            return check_answers(&other.to_string(), &ip);
        }
    };
    let (tx, rx) = std::sync::mpsc::channel();
    let lookup = name.clone();
    std::thread::Builder::new()
        .name("nb-fetch-dns".into())
        .spawn(move || {
            let r = (lookup.as_str(), port)
                .to_socket_addrs()
                .map(|it| it.map(|sa| sa.ip()).collect::<Vec<_>>());
            let _ = tx.send(r);
        })
        .map_err(|e| Refusal::new("network", format!("could not start the name lookup: {e}")))?;
    match rx.recv_timeout(timeout) {
        Ok(Ok(answers)) => check_answers(&name, &answers),
        Ok(Err(e)) => Err(Refusal::new(
            "offline",
            format!("could not resolve '{name}' (offline, or no such name): {e}"),
        )),
        Err(_) => Err(Refusal::new(
            "timeout",
            format!("resolving '{name}' took longer than {} s", timeout.as_secs_f64()),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v4(s: &str) -> Option<Class> {
        classify(s.parse().unwrap())
    }

    #[test]
    fn ipv4_classes() {
        for (a, c) in [
            ("0.0.0.0", Class::Unspecified),
            ("0.1.2.3", Class::Reserved),
            ("127.0.0.1", Class::Loopback),
            ("127.255.255.254", Class::Loopback),
            ("10.0.0.1", Class::Private),
            ("172.16.0.1", Class::Private),
            ("172.31.255.255", Class::Private),
            ("192.168.1.1", Class::Private),
            ("169.254.169.254", Class::LinkLocal),
            ("169.254.0.1", Class::LinkLocal),
            ("100.64.0.1", Class::Shared),
            ("100.127.255.255", Class::Shared),
            ("224.0.0.1", Class::Multicast),
            ("239.255.255.250", Class::Multicast),
            ("240.0.0.1", Class::Reserved),
            ("255.255.255.255", Class::Reserved),
            ("192.0.0.8", Class::Reserved),
            ("192.0.2.1", Class::Reserved),
            ("198.51.100.7", Class::Reserved),
            ("203.0.113.9", Class::Reserved),
            ("198.18.0.1", Class::Reserved),
            ("198.19.255.255", Class::Reserved),
            ("192.88.99.1", Class::Reserved),
        ] {
            assert_eq!(v4(a), Some(c), "{a}");
        }
        for a in [
            "1.1.1.1",
            "8.8.8.8",
            "104.26.1.167",
            "172.15.255.255",
            "172.32.0.0",
            "100.63.255.255",
            "100.128.0.0",
            "169.253.255.255",
            "192.169.0.0",
            "198.17.255.255",
            "198.20.0.0",
            "223.255.255.255",
        ] {
            assert_eq!(v4(a), None, "{a}");
        }
    }

    #[test]
    fn ipv6_classes_including_carried_ipv4() {
        for (a, c) in [
            ("::", Class::Unspecified),
            ("::1", Class::Loopback),
            ("fe80::1", Class::LinkLocal),
            ("febf:ffff::1", Class::LinkLocal),
            ("fc00::1", Class::UniqueLocal),
            ("fd12:3456::1", Class::UniqueLocal),
            ("ff02::1", Class::Multicast),
            ("fec0::1", Class::Reserved),
            ("2001:db8::1", Class::Reserved),
            ("2001::1", Class::Reserved),
            ("2001:1ff::1", Class::Reserved),
            ("3fff::1", Class::Reserved),
            ("100::1", Class::Reserved),
            ("5f00::1", Class::Reserved),
            ("64:ff9b:1::1", Class::Reserved),
            ("::127.0.0.1", Class::Reserved),
            ("::2", Class::Reserved),
            ("4000::1", Class::Reserved),
            // IPv4 carried in IPv6: mapped, NAT64, 6to4.
            ("::ffff:127.0.0.1", Class::Loopback),
            ("::ffff:10.1.2.3", Class::Private),
            ("::ffff:169.254.169.254", Class::LinkLocal),
            ("::ffff:0.0.0.0", Class::Unspecified),
            ("64:ff9b::7f00:1", Class::Loopback),
            ("64:ff9b::a9fe:a9fe", Class::LinkLocal),
            ("64:ff9b::c0a8:101", Class::Private),
            ("2002:7f00:1::1", Class::Loopback),
            ("2002:a00:1::", Class::Private),
            ("2002:6440:1::1", Class::Shared),
            ("2002:e000:1::1", Class::Multicast),
        ] {
            assert_eq!(v4(a), Some(c), "{a}");
        }
        for a in [
            "2606:4700:20::681a:1a7",
            "2a00:1450:4001::200e",
            "2001:200::1",
            "2001:4860:4860::8888",
            "::ffff:8.8.8.8",
            "64:ff9b::808:808",
            "2002:808:808::1",
            "3fff:1000::1",
        ] {
            assert_eq!(v4(a), None, "{a}");
        }
    }

    #[test]
    fn any_private_answer_refuses_the_host() {
        let public: IpAddr = "104.26.1.167".parse().unwrap();
        let private: IpAddr = "10.0.0.5".parse().unwrap();
        assert_eq!(
            check_answers("cdn.example.com", &[public, public]).unwrap(),
            vec![public]
        );
        let r = check_answers("cdn.example.com", &[public, private]).unwrap_err();
        assert_eq!(r.code, "address_private");
        assert!(
            r.message.contains("10.0.0.5") && r.message.contains("private"),
            "{}",
            r.message
        );
        let r = check_answers("x", &["::ffff:127.0.0.1".parse().unwrap()]).unwrap_err();
        assert!(r.message.contains("carried in IPv6"), "{}", r.message);
        assert_eq!(check_answers("x", &[]).unwrap_err().code, "offline");
    }

    #[test]
    fn literals_and_localhost_are_refused_without_the_network() {
        let t = Duration::from_secs(5);
        for h in [
            Host::V4("127.0.0.1".parse().unwrap()),
            Host::V4("169.254.169.254".parse().unwrap()),
            Host::V6("::1".parse().unwrap()),
        ] {
            assert_eq!(resolve_checked(&h, 443, t).unwrap_err().code, "address_private");
        }
        // `localhost` resolves locally (hosts file) to loopback.
        assert_eq!(
            resolve_checked(&Host::Name("localhost".into()), 443, t)
                .unwrap_err()
                .code,
            "address_private"
        );
    }
}
