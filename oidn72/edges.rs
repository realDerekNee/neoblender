
#[cfg(test)]
pub(super) fn edges(k: Key) -> (Vec<usize>,Vec<usize>) {
    let l=Layout::new("metal",k).unwrap();
    let cuts=|axis:&Axis|axis.spans.iter().skip(1).map(|s|s.origin+s.begin).collect();
    (cuts(&l.x), cuts(&l.y))
}
