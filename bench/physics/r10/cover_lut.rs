#[test]
fn r10_dump_layer_lut() {
    let mut lut=crate::metal_pt::shading_tables();
    let offset=lut.len();
    moments::append(&mut lut);
    assert_eq!(lut.len()-offset,1024);
    let raw:Vec<u8>=lut.iter().flat_map(|x|x.to_le_bytes()).collect();
    std::fs::write(std::env::var("NB_PROBE_TABLE").unwrap(),raw).unwrap();
    println!("original table length {offset}");
}
