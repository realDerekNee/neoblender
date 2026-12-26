"""Structural regressions that can break one pipeline without failing cargo check."""

import re
import unittest
from pathlib import Path

src = Path(__file__).resolve().parents[2] / "crates/neoblender-render/src"
metal = (src / "metal_pt.metal").read_text()
host = (src / "metal_pt.rs").read_text()


class Integration(unittest.TestCase):
    def test_prepared_roulette_only_on_dark_resolved_surfaces(self):
        start = metal.index("// Null hits above must consume alpha first.")
        end = metal.index("float3 smooth_n = n;", start)
        early = metal[start:end]
        self.assertLess(metal.index("if (ua < transparency)"), start)
        self.assertLess(end, metal.index("sample_surface(c,h.tri", start))
        for flag in ("P.limits.w", "!FC_HAS_VOLUME", "!FC_HAS_RASTER", "!fiber",
                     "!st.camera_ray", "!st.aov_open", "is_zero(m.emis.xyz)",
                     "if (st.terminate_next) return false", "!(m.flags & 4u)"):
            self.assertIn(flag, early)
        self.assertEqual(early.count("survive_surface(st.tp, s, interval_mass)"), 1)
        self.assertIn("rr = false;", early)
        emission = metal.index("st.tp * cl.emission * w", end)
        self.assertLess(emission, metal.index("if (rr && !survive_surface", emission))

    def test_packed_opaque_lobes_require_the_material_proof(self):
        # The packed library is also used for transmission. Neither an
        # ordinary generic shader nor its transmission sibling can use
        # the opaque assumptions merely because a slot count is small.
        self.assertIn("constant bool WF_PLAIN_OPAQUE = WF_LOBE_LIMIT != 0u && !FC_HAS_TRANSMISSION;", metal)
        proof = host.split("fn opaque_lobe_limit(", 1)[1].split("#[test]", 1)[0]
        for reject in ("flags & !1 != 0", "proc_id > 6", "transmission != 0.", "return 0;"):
            self.assertIn(reject, proof)
        gate = host.split("let lobe_limit = if can_specialize", 1)[1].split("let mut shade", 1)[0]
        gate = " ".join(gate.split())
        self.assertIn("else if can_specialize && !has_transmission", gate)
        self.assertIn('var("STILL_OPAQUE_LOBES").as_deref() == Ok("1")', gate)
        self.assertEqual(gate.count("opaque_lobe_limit("), 1)
        for kind in ("K_FIBER", "K_TRANSLUCENT", "K_SHEEN", "K_CONE"):
            self.assertRegex(metal, rf"!WF_PLAIN_OPAQUE && l\.kind\s*==\s*{kind}\b")

    def test_packed_diffuse_eval_preserves_visibility_and_pdf(self):
        # Slot zero holds the sole lobe in the packed layout. A caller
        # requesting the diffuse posterior must reach the full loop.
        self.assertIn("self.directional && !self.fixed_lobes && !self.inline_rays", host)
        body = metal.split("inline float4 eval_closure(", 1)[1]
        self.assertIn('var("STILL_SIMPLE_DIFFUSE")', host)
        self.assertEqual(host.count("#define NB_STILL_SIMPLE_DIFFUSE 1"), 1)
        fast = body.split("#ifdef NB_STILL_SIMPLE_DIFFUSE", 1)[1].split("#endif", 1)[0]
        checks = (
            "if (WF_PLAIN_OPAQUE && !diffuse_share)",
            "if (geo_trans) return float4(0);",
            "if (c.n == 1u && c.lobes[0].kind == K_DIFFUSE)",
            "if (hidden & RV_DIFFUSE) return float4(0);",
            "eval_lobe(l, wi, wo, false, true)",
            "(l.sw * r.w) / c.sw_sum",
        )
        offsets = [fast.index(s) for s in checks]
        self.assertEqual(offsets, sorted(offsets))

    def test_curve_and_fog_features_have_independent_storage(self):
        self.assertNotIn("m.flags |= 1 << 27", host)
        self.assertNotIn("m.flags & (1u << 27)", metal)
        self.assertIn("strand_colors_start = objinv.len() as u32 + 1", host)
        self.assertIn("P.strand_colors_start - 1u", metal)
        self.assertIn("FC_FOG_VARIANT [[function_constant(18)]]", metal)
        self.assertIn("FC_FOG_MODE = FC_RIG_FOG ? 1u : FC_FOG_VARIANT", metal)
        self.assertIn("let fog_mode = variant & 3;", host)
        self.assertIn("if variant == RIG_FOG", host)
        self.assertIn("self.wf_rig[bank].get_or_init", host)
        self.assertIn("NonNull::from(&fog_mode).cast(), MTLDataType::UInt, 18", host)
        # Now two fog bits are part of each shade group. Verify the address layout,
        # not the former spelling of the outer allocation multiplier.
        layout = " ".join(host.split())  # rustfmt can wrap the packed index between fields.
        self.assertIn("WF_VARIANTS: usize = WF_GROUPS << 10;", layout)
        self.assertIn("((source_query as usize) << 5)", layout)
        self.assertIn("((shade.cache_group() << 2) | fog_mode as usize) << 2", layout)
        self.assertIn("((mesh_volume as usize) << 1) | transport as usize) << 6", layout)
        self.assertIn("wf_spec: (0..(WF_VARIANTS * if inline_mode() == 0 { 1 } else { 2 }))", layout)
        self.assertRegex(host, r"self\.wf_packed\s*\.get_or_init\(\|\| \(0\.\.\(3 << 10\)\)")
        for group in (0, 1, 3):
            slots = {((((group << 2) | fog) << 2 | transport) << 6) | scene
                     for fog in range(4) for transport in range(4) for scene in range(64)}
            self.assertEqual(slots, set(range(group << 10, (group + 1) << 10)))

    def test_material_features_preserve_all_ray_visibility_masks(self):
        for name, bit in (("MATERIAL_TINTED_GLOSS", 29), ("MATERIAL_NOISE_BUMP", 30),
                          ("TEXTURE_ALPHA_GLOSS", 3)):
            self.assertIn(f"const {name}: u32 = 1 << {bit};", host)
            self.assertIn(f"#define {name} (1u << {bit})", metal)
            self.assertIn(f"flags |= {name};" if bit > 3 else f"tm.ids1[3] |= {name};", host)
            self.assertIn(f"m.flags & {name}" if bit > 3 else f"tm.ids1.w & {name}", metal)
        self.assertIn("((m.ray_hidden & 31) << 24)", host)
        self.assertIn("(m.flags >> 24u) & 31u", metal)
        self.assertIn("Some(&state.spec_levels), &state.alpha_gloss", host)
        for hidden in range(32):
            for features in range(8):
                flags = (hidden << 24) | ((features & 3) << 29)
                tex = (0xabcde << 8) | 7 | ((features >> 2) << 3)
                self.assertEqual((flags >> 24) & 31, hidden)
                self.assertFalse(flags & (1 << 31))
                self.assertEqual(tex >> 8, 0xabcde)
                self.assertEqual(tex & 7, 7)

    def test_production_energy_proposal_matches_timed_job(self):
        from energy import replay_flags
        normal = replay_flags(dict(light_sampling="auto", sun_sampling="split", controls=[0, 0, 0]))
        portal = replay_flags(dict(light_sampling="portal-diffuse", sun_sampling="mis", controls=[5.5, 3, 1.2]))
        self.assertEqual((normal["NB_CLAMP_INDIRECT"], normal["NB_FILTER_GLOSSY"]), (0, 0))
        self.assertEqual((portal["NB_CLAMP_INDIRECT"], portal["NB_FILTER_GLOSSY"]), (1, 1))
        self.assertNotIn("NB_STILL_GLOBAL_LIGHTS", normal)
        self.assertNotIn("NB_STILL_SUN", normal)
        self.assertEqual(portal["NB_STILL_GLOBAL_LIGHTS"], "portal-diffuse")
        self.assertEqual(portal["NB_STILL_SUN"], "mis")
        with self.assertRaises(KeyError):
            replay_flags({})

    def test_small_command_bands_are_preserved_on_replay(self):
        from energy import replay_flags
        base = dict(light_sampling="auto", sun_sampling="split", controls=[5.5, 3, 1.2])
        self.assertNotIn("NB_CORE_BANDS", replay_flags(base))
        self.assertNotIn("NB_CORE_PACED", replay_flags(base))
        self.assertEqual(replay_flags(dict(base, paced=True))["NB_CORE_PACED"], 1)
        self.assertEqual(replay_flags(dict(base, band_policy="small"))["NB_CORE_BANDS"], "small")

    def test_product_defaults_use_standard_denoising(self):
        from stills import FLAGS, CORE, WATER
        options = {**FLAGS, **CORE}
        self.assertEqual(options["NB_DENOISER"], "quality")
        self.assertEqual(options["NB_OIDN_PREFILTER"], "accurate")
        for key in ("NB_CORE_AUX", "NB_CORE_GLASS_AUX", "NB_CORE_NET", "NB_CORE_LOW_AUX"):
            self.assertNotIn(key, options)
        self.assertEqual(WATER["NB_CORE_AUX"], "selective")

    def test_joint_denoiser_keeps_sample_and_energy_profile(self):
        from summary import production_budget
        from energy import replay_flags
        self.assertEqual(production_budget("neo_32joint"), production_budget("neo_32"))
        for tag in ("cycles_32", "neo_32_unknown", "neo_0", "neo_joint"):
            with self.assertRaises(ValueError):
                production_budget(tag)
        args = dict(light_sampling="auto", sun_sampling="split", joint=True, controls=[0, 10, 1])
        with self.assertRaises(ValueError):
            replay_flags(dict(args, denoiser="oidn-quality-metal"))
        flags = replay_flags(dict(args, denoiser="oidn-full-joint-metal"))
        self.assertEqual(flags["NB_CORE_NET"], "joint-full")
        self.assertEqual(flags["NB_ADAPTIVE"], 0)
        self.assertEqual(flags["NB_CORE_LOW_AUX"], 1)

    def test_native_r6_requires_both_profiles_and_all_six_needles(self):
        import tempfile
        from summary import r6_checks
        with tempfile.TemporaryDirectory(dir=src.parents[2]) as tmp:
            base = Path(tmp)
            report = base / "post-r6"
            report.mkdir()
            (base / "saved-controls.json").write_text("{}")
            self.assertIsNone(r6_checks(base))
            (base / "revision.txt").write_text("abc")
            (report / "receipt.json").write_text('{"head":"abc","adapter":"native-r6"}')
            for label in ("metal-product", "metal-physics"):
                rev = report / label / "integrated10" / "revision.txt"
                rev.parent.mkdir(parents=True)
                rev.write_text("abc")
                for suite, n in (("common", 45), ("needle", 6)):
                    target = report / f"{label}-{suite}.csv"
                    text = "run,branch,check,passed\n" + "".join(
                        f"{label},integrated10,{i},True\n" for i in range(n)
                    )
                    target.write_text(text)
            self.assertTrue(r6_checks(base))
            target.write_text(text.replace(",5,True", ",5,False"))
            self.assertFalse(r6_checks(base))
            target.write_text(text.replace(",5,True", ",4,True"))
            self.assertIsNone(r6_checks(base))
            target.write_text(text)
            rev.write_text("other")
            self.assertFalse(r6_checks(base))

    def test_r7_cannot_retroactively_cover_r11_or_use_r6_next_round(self):
        from tempfile import TemporaryDirectory
        from summary import native_checks
        with TemporaryDirectory(dir=src.parents[2]) as temp:
            root = Path(temp) / "r12"
            report = root / "post-r7"
            report.mkdir(parents=True)
            (root / "revision.txt").write_text("abc")
            self.assertIsNone(native_checks(root))
            for label in ("metal-product", "metal-physics"):
                branch = report / label / "integrated12"
                branch.mkdir(parents=True)
                (branch / "revision.txt").write_text("abc")
                for suite, n in (("common", 45), ("needle", 6)):
                    keys = ["roughglass", "metal", "grazing", "coat"] if suite == "common" else []
                    keys += [str(i) for i in range(len(keys), n)]
                    (report / f"{label}-{suite}.csv").write_text("run,branch,check,passed\n" + "".join(
                        f"{label},integrated12,{key},True\n" for key in keys))
            receipt = report / "receipt.json"
            receipt.write_text('{"head":"abc","adapter":"native-r6"}')
            self.assertFalse(native_checks(root))
            receipt.write_text('{"head":"abc","adapter":"native-r7"}')
            self.assertTrue(native_checks(root))
            common = report / "metal-physics-common.csv"
            common.write_text(common.read_text().replace("roughglass", "missing"))
            self.assertFalse(native_checks(root))
            common.write_text(common.read_text().replace("missing", "roughglass"))
            other = root.rename(root.with_name("r11"))
            self.assertIsNone(native_checks(other))

    def test_specialization_ids(self):
        pairs = re.findall(r"constant (?:bool|uint) (FC_\w+) \[\[function_constant\((\d+)\)\]\]", metal)
        self.assertEqual(len({n for _, n in pairs}), len(pairs))
        self.assertEqual(
            {k: dict(pairs)[k] for k in ("FC_FIXED_LOBES", "FC_RECT_ENTRIES", "FC_MESH_VOLUME", "FC_TABLE")},
            {"FC_FIXED_LOBES": "9", "FC_RECT_ENTRIES": "10", "FC_MESH_VOLUME": "11", "FC_TABLE": "15"},
        )

    def test_new_constants_and_history_have_independent_storage(self):
        for feature, index in (("RECT_PROJECTED", 12), ("PATH_FEATURES", 13), ("SHUTTER", 14)):
            self.assertIn(f"FC_{feature} [[function_constant({index})]]", metal)
        self.assertIn("p.flight_guide != 0u", metal)
        self.assertIn("params.flight_guide = 1;", host)
        self.assertNotIn("guide_mode |= 0x200;", host)
        self.assertIn("flight_guide", metal.split("struct Params {", 1)[1].split("};", 1)[0])
        self.assertIn("uint2 transparency", metal.split("struct Params {", 1)[1].split("};", 1)[0])

    def test_liquid_pilot_reserves_flight_buffer(self):
        self.assertNotIn("FLIGHT_GUIDE", metal)
        self.assertIn("P.flight_guide==0u", metal)
        adaptive = metal.split("kernel void adaptive_check(", 1)[1].split("kernel void adaptive_dilate", 1)[0]
        self.assertEqual(adaptive.count("float err="), 1)
        self.assertEqual(adaptive.count("abs(c-2.f*half_sum[i].xyz)"), 1)

    def test_distinct_repair_and_caustic_bits(self):
        self.assertIn("0x1_1000", host)
        self.assertIn("0x400 | 0x8000", host)
        self.assertIn("P.guide_mode & 0x10000u", metal)
        self.assertIn("P.guide_mode & 0x400u", metal)

    def test_layer_cache_and_reference_energy_guards(self):
        self.assertIn("if ((m.flags & ~3u) != 0u) return;", metal)
        self.assertEqual(metal.count("if ((m.flags & ~3u) == 0u &&"), 2)
        self.assertEqual(metal.count("if (l.kind > K_GLASS) return"), 2)
        self.assertEqual(metal.count("if (!sharp_caustics(P) && FC_HAS_VOLUME"), 2)
        self.assertIn("if (NB_UNCLAMPED || ctx.P->transport.indirect <= 0.f) return c * lamp;", metal)
        self.assertIn("ctx.P->transport.indirect*mass/max(dot(abs(c),float3(1.f))", metal)
        self.assertIn("NonNull::from(&mask).cast(), MTLDataType::UInt, 14", host)

    def test_params_replay_is_appended(self):
        params = metal.split("struct Params {", 1)[1].split("};", 1)[0]
        order = [
            "sample_group",
            "group_count",
            "precise_hit",
            "glass_guide",
            "liquid_offset",
            "fast_gi",
            "packed_refine",
            "replay_offset",
            "flight_guide",
            "transparency",
        ]
        offsets = [params.index(key) for key in order]
        self.assertEqual(offsets, sorted(offsets))
        self.assertIn("size_of::<Params>() == 688", host)

    def test_scene_transport_layout_matches_metal(self):
        # Six scalar words, then a 48-byte transport, then the previous light fields.
        self.assertRegex(host, r"max_bounce: u32,\s+transport: crate::pathtracer::transport::Transport,\s+n_lights: u32,")
        self.assertRegex(metal, r"uint seed, max_bounce;\s+Transport transport;\s+uint n_lights, n_mesh;")
        rust = (src / "pathtracer" / "transport.rs").read_text()
        layout = rust.split("struct Transport {", 1)[1].split("}", 1)[0]
        gpu = metal.split("struct Transport {", 1)[1].split("};", 1)[0]
        expected = []
        for kind, names in re.findall(r"(uint|float) ([^;]+);", gpu):
            expected.extend((field.strip(), {"uint": "u32", "float": "f32"}[kind]) for field in names.split(","))
        # Both former padding words are live. Pin the offsets as well as comparing layouts.
        actual = re.findall(r"pub (\w+): (u32|f32),", layout)
        self.assertEqual(actual[10:], [("flat_lights", "u32"), ("packet_shift", "u32")])
        self.assertIn("params.transport.packet_shift = if coherent", host)
        self.assertIn("uint shift = P.transport.packet_shift;", metal)
        self.assertNotIn("P.transport.pad0", metal)
        self.assertEqual(len(actual), 12)
        self.assertEqual(actual, expected)


class Totals(unittest.TestCase):
    def test_workload_is_ratio_of_sums(self):
        from summary import NAMES, aggregate, result

        rows = [result(name, 1, 2, True, True) for name in NAMES[:-1]]
        rows.append(result("film", 100, 300, True, True))
        self.assertAlmostEqual(aggregate(rows, True, True)["full_speedup"], 314 / 107)
        self.assertIsNone(aggregate(rows)["full_speedup"])
        self.assertIsNone(aggregate(rows, True, False)["full_speedup"])
        self.assertIsNone(aggregate(rows, False, True)["full_speedup"])
        rows[-1] = result("film", 100, 300, False, True)
        self.assertIsNone(aggregate(rows)["full_speedup"])
        self.assertEqual(aggregate(rows)["subset_speedup"], 2)

    def test_all_regions_and_frame_pairs_must_pass(self):
        from film_gate import passes

        row = {f"{tag}_{key}": 1 for tag in ("neo", "still", "cycles") for key in ("db", "crop", "moving", "mse_delta")}
        self.assertTrue(passes(row))
        for tag in ("still", "cycles"):
            for key, value in (("db", 2), ("crop", 2), ("moving", 0), ("mse_delta", 0)):
                self.assertFalse(passes({**row, f"{tag}_{key}": value}))
        self.assertTrue(passes({k: "" if k.endswith(("moving", "delta")) else v for k, v in row.items()}))

    def test_missing_seed_fails_closed(self):
        from summary import best_seed_set

        rows = [
            {"trial": "product-fast-1", "ms": 1, "ok": "True"},
            {"trial": "product-other-2", "ms": 1, "ok": "True"},
        ]
        self.assertIsNone(best_seed_set(rows, "product", (1, 2))[0])
        rows.append({"trial": "product-fast-2", "ms": 3, "ok": "False"})
        self.assertEqual(best_seed_set(rows, "product", (1, 2)), (0.002, False, "fast"))

    def test_no_ratio_on_one_sided_match(self):
        from summary import result

        self.assertIsNone(result("water", 1, 30, True, False)["speedup"])
        self.assertIsNone(result("film", 1, 30, True, None)["speedup"])
        with self.assertRaises(ValueError):
            result("volume", 0, 10, True, True)

    def test_product_outliers_cannot_exceed_the_timed_control(self):
        from measure import require_control

        rows = [
            dict(trial="cycles", ok=True, outliers=7),
            dict(trial="equal", ok=True, outliers=7),
            dict(trial="higher", ok=True, outliers=8),
        ]
        require_control(rows, "cycles", ("outliers",), ("outliers",))
        self.assertEqual([r["ok"] for r in rows], [True, True, False])
        self.assertEqual(rows[-1]["vs_cycles_misses"], "outliers")

    def test_actual_control_supersedes_the_nominal_gate(self):
        from measure import require_control

        rows = [
            {"trial": "c", "ok": True, "db": 35, "p99": 3.832},
            {"trial": "a", "ok": True, "db": 36, "p99": 3.834},
            {"trial": "b", "ok": True, "db": 34, "p99": 3.7},
        ]
        require_control(rows, "c", ("db", "p99"), ("p99",))
        self.assertEqual([r["ok"] for r in rows], [True, False, False])
        self.assertEqual(rows[1]["vs_cycles_misses"], "p99")
        self.assertEqual(rows[2]["vs_cycles_misses"], "db")


class LinearParity(unittest.TestCase):
    def test_reject_corrupted_linear_evidence(self):
        from summary import energy_passes

        good = dict(mean_pct=2, worst_pct=3, red_pct=3, green_pct=2, blue_pct=1,
                    mean=102, ref_mean=100, nonfinite=0)
        self.assertTrue(energy_passes(good))
        for change in (dict(red_pct=100), dict(blue_pct=-100), dict(worst_pct=1),
                       dict(green_pct="nan"), dict(red_pct=""), dict(mean=200),
                       dict(ref_mean=0), dict(nonfinite=1), dict(mean_pct=None)):
            with self.subTest(change=change):
                self.assertFalse(energy_passes(good | change))
        for key in good:
            with self.subTest(missing=key):
                self.assertFalse(energy_passes({k: v for k, v in good.items() if k != key}))


    def test_reject_energy_bias_even_when_every_frame_and_probe_passes(self):
        import csv
        import tempfile
        from summary import NAMES, SCENES, SEEDS, aggregate, certify, reference_checks, result

        def write(path, data):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=data[0])
                writer.writeheader()
                writer.writerows(data)

        rows = [result(name, 1, 2, True, True, "neo_32" if name in ("monster", "classroom") else "core") for name in NAMES]
        trials = [f"{name}-core-{seed}" for name in SCENES for seed in SEEDS]
        trials += ["monster32", "classroom32", "volume", "water-core-42", "water-core-171", "water-core-353"]
        energy = [dict(trial=t, NB_PHYSICS_REFERENCE=1, nonfinite=0, mean_pct=0, worst_pct=0) for t in trials]
        with tempfile.TemporaryDirectory(dir=src.parents[2]) as tmp:
            base = Path(tmp)
            write(base / "physics/metal-reference.csv",
                  [dict(check=i, passed=True, run="metal-reference") for i in range(45)])
            for mean, worst, expected in [
                (0, 0, 2.0), (100, 100, None), (-100, 100, None), (2, 3, 2.0),
                (-2, 3, 2.0), (2.00001, 2.5, None), (-2.00001, 2.5, None),
                (0, 3.00001, None), (0, -3.00001, None), (float("nan"), 0, None),
            ]:
                with self.subTest(mean=mean, worst=worst):
                    energy[trials.index("classroom32")].update(mean_pct=mean, worst_pct=worst)
                    write(base / "linear/energy.csv", energy)
                    passed = reference_checks(base, rows)
                    actual = aggregate(rows, passed, True)
                    self.assertEqual(actual["full_speedup"], expected)

                    self.assertIsNone(actual["subset_speedup"])
                    certified = [r.copy() for r in rows]
                    certify(base, certified, True)
                    classroom = next(r for r in certified if r["scene"] == "classroom")
                    self.assertEqual(classroom["speedup"], expected)
                    self.assertTrue(classroom["display_pair_ok"])
                    self.assertEqual(classroom["qualified"], expected is not None)
            energy[trials.index("classroom32")].update(mean_pct=0, worst_pct=0)
            write(base / "linear/energy.csv", energy + [energy[0]])
            self.assertFalse(reference_checks(base, rows))
            write(base / "linear/energy.csv", energy[:-1])
            self.assertIsNone(reference_checks(base, rows))
            certify(base, rows, False)
            self.assertIsNone(rows[-2]["speedup"])
            self.assertIsNone(rows[-1]["speedup"])
            self.assertEqual(rows[0]["speedup"], 2.0)


class VolumeParity(unittest.TestCase):
    def test_compare_to_measured_faster_half(self):
        from summary import volume_passes

        v = dict(psnr=40.0, ssim=0.95, detail=36.0, outliers=5)
        pair = dict(seconds=[2, 1], NB_A=v, B_A=v, NB_B=v, A_B=v, vs2048=v, controls2048=[v, v])
        self.assertTrue(volume_passes(pair))
        for delta in (dict(psnr=41), dict(ssim=0.96), dict(detail=37), dict(outliers=4)):
            self.assertFalse(volume_passes(pair | dict(controls2048=[v, v | delta])))
            self.assertFalse(volume_passes(pair | dict(seconds=[1, 2], controls2048=[v | delta, v])))
        self.assertFalse(volume_passes(pair | dict(controls2048=[])))
        self.assertFalse(volume_passes(pair | dict(B_A=v | dict(psnr=41))))
