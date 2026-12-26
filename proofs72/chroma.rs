
#[test]
fn review72_chroma_prevents_region_composition() {
    // The final pixels of a raw sub-window still differ with this option,
    // so the patch entry point must refuse before modifying the destination.
    let error = validate_region_effects().unwrap_err();
    assert!(error.contains("NB_STILL_GUIDED_CHROMA=1") && error.contains("full frame"));
}
