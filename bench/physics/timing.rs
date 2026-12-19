        // One warm-up. The scored HDR film comes from the last timed render.
        let repeats = v["repeats"].as_u64().unwrap();
        let mut seconds = vec![];
        for j in 0..=repeats {
            let start = std::time::Instant::now();
            let (image, stats) = render_pathtrace_with_stats(&scene, &frame, &opts);
            let elapsed = start.elapsed().as_secs_f64();
            std::hint::black_box(&image);
            let hdr = neoblender_render::pathtracer::physics_film();
            assert_eq!(stats.device, args[3]);
            assert_eq!(stats.denoiser, "none");
            assert_eq!(hdr.len(), (opts.width * opts.height) as usize);
            assert!(hdr.iter().flatten().all(|x| x.is_finite()));
            if j > 0 {
                seconds.push(elapsed);
            }
            if j == repeats {
                let bytes: Vec<_> = hdr.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(&path, bytes).unwrap();
            }
        }
        println!("{}", json!({"name":name, "device":args[3], "denoiser":"none",
            "spp":opts.samples, "seed":opts.seed, "seconds":seconds}));
    }
}
