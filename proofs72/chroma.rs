
#[test]
fn review72_crop_and_full_chroma_agree() {
    // Fixed input planes from retains_illumination_tint_without_brightness_noise.
    // Exercise the real post-OIDN gate with identical neighbourhoods. This
    // isolates the gate, not the behaviour of OIDN on different crop sizes.
    let render = |win: Window| {
        let wu = win.w as usize;
        let n = wu * win.h as usize;
        let albedo = vec![[0.5; 3]; n];
        let mut color = vec![[0.501, 0.5, 0.499]; n];
        color[n/2] = [2.004, 2., 1.996];
        let mut v = vec![[0.48, 0.50, 0.52]; n];
        let output = Output::Still;
        let transmissive = false;
        let choice = Denoiser::OidnQuality;
        // POST_OIDN_GATE
        v[n/2]
    };
    let full = render(Window::full(517,517));
    let crop = render(Window { x:128, y:128, w:261, h:261, film_w:517, film_h:517 });
    println!("identical input planes at film centre: full {full:?}, crop {crop:?}");
    assert_eq!(full,crop,"a regional patch must use the same chroma restoration");
}
