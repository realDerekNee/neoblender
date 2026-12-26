"""Offline regression cases for the Studio score table. No hardware or queue."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import report


class ScoreRows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.out = self.root / "review"

    def record(self, key, doc, **notes):
        src = self.work / key
        src.mkdir(exist_ok=True)
        (src / "summary.json").write_text(json.dumps(doc))
        (self.root / "review.json").write_text(json.dumps({key: notes}))
        return src

    @staticmethod
    def png(path, size=(1920, 1080)):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size).save(path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def build(self, key):
        report.make(self.root)
        data = json.loads((self.out / "data.json").read_text())
        return next(s for s in data if s["scene"] == key)

    def test_unmeasured_does_not_imply_unsupported(self):
        report.make(self.root)
        page = (self.out / "index.html").read_text()
        self.assertNotIn("该接口不支持", page)
        self.assertEqual(page.count("无本轮成片"), 33)
        with (self.out / "scores.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 33)
        self.assertEqual({r["状态"] for r in rows}, {"未测"})
        self.assertTrue(all(not r["热帧中位 ms"] for r in rows))

    def test_incomplete_keeps_verified_arms_only(self):
        src = self.work / "spring"
        src.mkdir()
        arm = dict(first_ms=246, raw_ms=[246, 150, 240], warm_ms=195, process_ms=733,
                   status="measured", controls=dict(devices=["Real GPU"], actual_mean_spp=None,
                   missing_inputs=["/private/studio/input"], sampling=dict(threshold=.01)))
        row = dict(order=["cycles", "candidate"], seed=11, arms=dict(cycles=arm, candidate=dict(status="incomplete")))
        (src / "summary.json").write_text(json.dumps(dict(cap=96, main=dict(status="blocked"), rounds=[row])))
        (self.root / "review.json").write_text(json.dumps(dict(spring=dict(state="中止", notes="A < B"))))
        report.make(self.root)
        page = (self.out / "index.html").read_text()
        self.assertIn("A &lt; B", page)
        self.assertEqual(page.count("该接口不支持"), 1)
        raw = (self.out / "data.json").read_text()
        self.assertNotIn("/private", raw)
        scene = json.loads(raw)[0]
        self.assertEqual(scene["times"], dict(cycles=195, main=None, candidate=None))
        self.assertEqual(scene["rows"][0]["values"]["cycles"]["controls"]["sampling"]["threshold"], .01)

    def test_partial_production_keeps_originals_in_the_requested_round(self):
        arms = dict(cycles=dict(status="measured", raw_ms=[8, 6, 4], first_ms=8, warm_ms=5,
                                process_ms=20, controls={}), main=dict(status="incomplete"))
        row = dict(seed=17431, order=list(report.ROLES), arms=arms)
        src = self.record("classroom", dict(scene="classroom", cap=96, status="stopped", rounds=[row, row]),
                          round=2)
        self.png(src / "round-1/candidate/frame.png")
        self.png(src / "round-2/cycles/worker.png")
        self.png(src / "round-2/main/first-AgX.png")
        scene = self.build("classroom")
        self.assertEqual(scene["times"], dict(cycles=5, main=None, candidate=None))
        self.assertEqual(scene["images"]["cycles"]["source"], "round-2/cycles/worker.png")
        self.assertNotIn("candidate", scene["images"])
        self.assertFalse(scene["images"]["main"]["verified"])
        page = (self.out / "index.html").read_text()
        for text in ("第 2 轮", "种子 17431", "原生 AgX 首帧，视图未对齐", "Standard · Cycles 原图"):
            self.assertIn(text, page)
        self.assertNotIn("classroom-candidate.png", page)

    def test_pre_display_product_keeps_only_native_images_of_this_seed(self):
        key = "phone_dark"
        src = self.record(key, dict(scene=key, status="incomplete", cap=256, rows=[]))
        sha = self.png(src / "365/main/phone_dark_256spp.png", (1280, 720))
        self.png(src / "2027/embedded-2027/phone_dark_256spp.png", (1280, 720))
        self.png(src / "365/embedded-365/phone_dark_128spp.png", (1280, 720))
        self.png(src / "reference/reference.png", (1280, 720))
        scene = self.build(key)
        self.assertEqual(scene["images"]["main"]["sha256"], sha)
        self.assertFalse(scene["images"]["main"]["verified"])
        self.assertEqual(scene["rows"][0]["seed"], 365)
        self.assertFalse(scene["rows"][0]["values"])
        self.assertFalse(scene["images"]["cycles"] or scene["images"]["candidate"])
        with (self.out / "scores.csv").open(encoding="utf-8-sig") as f:
            row, = (r for r in csv.DictReader(f) if r["场景"] == "Phone" and r["引擎"] == "main")
        self.assertEqual(row["状态"], "未完成，未计时")
        self.assertIn("原生 AgX 末帧", row["本页图像"])
        self.assertFalse(row["热帧中位 ms"])

    def test_shared_ticket_only_attributes_tile_stop_to_its_owner(self):
        root = self.work.resolve() / "speaker_light"
        folder = root / "tickets/speaker_light-000-365"
        folder.mkdir(parents=True)
        log = folder / "main.log"
        log.write_text("Metal trace tile 198 out of budget 59.39 ms")
        (folder / "lease.json").write_text(json.dumps(dict(
            ticket=folder.name, valid=False, device=True, files={"main.log": report.sha256(log)})))

        def worker(role):
            return report.ticket_evidence(self.work.resolve(), root, root.name, role, dict(ticket=folder.name), {})

        self.assertIn("59.39", worker("main")["reason"])
        self.assertIn("同票", worker("cycles")["reason"])
        self.assertNotIn("log", worker("cycles"))

    def test_visual_product_never_inherits_clocks(self):
        scene = "phone_dark"
        src = self.work / (scene + "-visual")
        roles = ("cycles", "main", "candidate")
        row = dict(seed=365, order=list(roles), tickets={}, linear={}, png_sha256={}, display_psnr_db={},
                   receipts={}, raw_ms={}, warm_ms={}, process_ms={})
        original, leases = {}, {}
        for role in roles:
            prior = role != "candidate"
            folder = self.work / scene if prior else src
            label = "phone_dark-000-365" if prior else "phone_dark-000-visual-365-candidate"
            lease = folder / "tickets" / label / "lease.json"
            lease.parent.mkdir(parents=True, exist_ok=True)
            lease.write_text(json.dumps(dict(ticket=label, valid=not prior,
                                             competitors=[[42, "ffmpeg"]] if prior else [])))
            if prior:
                original["365"] = report.sha256(lease)
            else:
                leases[label] = {"sha256": report.sha256(lease)}
            row["tickets"][role] = str(lease.parent.relative_to(self.work))
            row["png_sha256"][role] = self.png(src / "365" / (role + ".png"), (1280, 720))
            row["display_psnr_db"][role] = 37.2
            row["linear"][role] = {"noise_pct": 3.4}
            row["receipts"][role] = {}
            row["raw_ms"][role], row["warm_ms"][role], row["process_ms"][role] = [5, 2, 4], 3, 11
        doc = dict(scene=scene, status="diagnostic", visual_only=True, cap=256, original=scene, rows=[row],
                   prior_roles=list(roles[:2]), original_sha256={"leases": original}, leases=leases,
                   reference={"linear_sha256": "available"})
        (src / "summary.json").write_text(json.dumps(doc))
        (self.root / "review.json").write_text(json.dumps({scene: {"path": src.name}}))
        report_row = self.build(scene)
        self.assertTrue(all(t is None for t in report_row["times"].values()))
        self.assertTrue(all(img["verified"] for img in report_row["images"].values()))
        self.assertIn("原票末帧", report_row["images"]["main"]["caption"])
        self.assertIn("补拍单帧", report_row["images"]["candidate"]["caption"])
        with (self.out / "scores.csv").open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["场景"] == "Phone"]
        for r in rows:
            self.assertFalse(r["首帧 ms"] or r["热帧中位 ms"] or r["进程总耗时 ms"])
            self.assertEqual(r["显示域 PSNR dB"], "37.2")
            self.assertEqual(r["残差噪声 %"], "3.4")
        lease.write_text(lease.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed visual lease"):
            self.build(scene)

    def test_bad_png_does_not_hide_a_verified_peer(self):
        key = "perfume_glass"
        row = dict(seed=365, order=list(report.ROLES), raw_ms={"cycles": [9, 4, 6]},
                   warm_ms={"cycles": 5}, process_ms={"cycles": 22, "display": 8},
                   linear={"cycles": {}}, receipts={"cycles": {}})
        src = self.work / key / "365"
        row["png_sha256"] = dict(cycles=self.png(src / "cycles.png", (1280, 720)), main="bad")
        self.png(src / "main.png", (1280, 720))
        self.png(src / "candidate.png", (1280, 719))
        self.record(key, dict(scene=key, cap=128, rows=[row], status="incomplete"))
        scene = self.build(key)
        self.assertEqual(scene["times"], dict(cycles=5, main=None, candidate=None))
        self.assertTrue(scene["images"]["cycles"]["verified"])
        self.assertIn("哈希不符", scene["images"]["main"]["problem"])
        self.assertIn("尺寸不符", scene["images"]["candidate"]["problem"])
        self.assertTrue((self.out / "perfume_glass-cycles.png").samefile(src / "cycles.png"))
        self.assertFalse((self.out / "perfume_glass-main.png").exists())

    def test_registration_and_selection_are_not_inferred_from_filenames(self):
        doc = dict(scene="spring", cap=96, status="stopped", rounds=[])
        for changes in ({"scene": "monster"}, {"cap": 32}, {"target": {"frame": 6}},
                        {"rounds": [dict(seed=1, order=["cycles"], arms={})]},
                        {"rounds": [dict(seed=17431, order=["cycles"],
                                         arms={"cycles": {"ticket": "spring-000-2-cycles"}})]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.record("spring", {**doc, **changes})
                report.make(self.root)
        for notes in ({"path": "../other"}, {"seed": 999}, {"round": 0}, {"seed": 365, "round": 2}):
            with self.subTest(notes=notes), self.assertRaises(ValueError):
                self.record("spring", doc)
                self.record("phone_dark", dict(scene="phone_dark", cap=256, rows=[]), **notes)
                report.make(self.root)

    def test_registered_alias_and_exact_round_receipt(self):
        path = self.work / "trial/spring/round-1/candidate/frame.png"
        arm = dict(status="measured", first_ms=8, raw_ms=[8, 5, 3], warm_ms=4,
                   process_ms=20, controls={}, role="candidate", ticket="spring-000-1-candidate",
                   png_sha256=self.png(path, (2164, 1080)))
        row = dict(seed=17431, order=["cycles", "candidate"],
                   arms=dict(cycles=dict(status="incomplete"), candidate=arm))
        doc = dict(scene="spring", status="stopped", cap=96, rounds=[row], main=dict(status="blocked"))
        (path.parents[2] / "summary.json").write_text(json.dumps(doc))
        receipt = path.parents[2] / "tickets" / arm["ticket"]
        receipt.mkdir(parents=True)
        (receipt / "lease.json").write_text(json.dumps(dict(ticket=arm["ticket"], valid=True)))
        (self.root / "review.json").write_text(json.dumps(dict(spring=dict(path="trial/spring"))))
        scene = self.build("spring")
        self.assertTrue(scene["images"]["candidate"]["verified"])
        self.assertEqual(scene["rows"][0]["status"]["main"], "blocked")
        self.assertIn("Filmic", scene["images"]["candidate"]["caption"])
        arm["warm_ms"] = 8
        (path.parents[2] / "summary.json").write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "clocks"):
            report.make(self.root)

    def test_visual_only_sources_and_failed_command_in_downloads(self):
        original = self.work / "spring"
        output = self.work / "spring-diagnostic"
        rel = "round-1/cycles/frame.png"
        sha = self.png(original / rel, (2164, 1080))
        self.png(output / rel, (2164, 1080))
        arms = {}
        for role, root in (("cycles", original), ("candidate", output)):
            ticket = f"spring-000-1-{role}"
            folder = root / "tickets" / ticket
            folder.mkdir(parents=True)
            arm = arms[role] = dict(status="incomplete", ticket=ticket)
            lease = dict(ticket=ticket, valid=False, device=False, events=[], files={})
            if role == "cycles":
                arm.update(timing_valid=False, reason="ffmpeg contention", png_sha256=sha)
                lease.update(competitors=[[88, "ffmpeg"]])
            else:
                # A completed worker cannot make a failed lease count.
                arm.update(status="measured", raw_ms=[8, 6, 4], first_ms=8, warm_ms=5, process_ms=20, controls={})
                log = folder / "post.log"
                log.write_text("NB_REVIEW_LIMIT ms=1508.440292 status=4\n")
                lease["files"]["post.log"] = hashlib.sha256(log.read_bytes()).hexdigest()
            (folder / "lease.json").write_text(json.dumps(lease))
        row = dict(seed=17431, order=["cycles", "candidate"], arms=arms)
        doc = dict(scene="spring", status="stopped", cap=96, rounds=[row], main=dict(status="blocked"),
                   visual_only=True, contested_sha256={rel: sha})
        (output / "summary.json").write_text(json.dumps(doc))
        (self.root / "review.json").write_text(json.dumps(dict(spring=dict(path=output.name))))
        scene = self.build("spring")
        self.assertFalse(any(scene["times"].values()))
        self.assertEqual(scene["images"]["cycles"]["origin"], "work/spring-diagnostic/" + rel)
        self.assertEqual(scene["images"]["cycles"]["original"], "work/spring/" + rel)
        page = (self.out / "index.html").read_text()
        for text in ("未通过对照检查", "外部 ffmpeg 干扰", "1,508.44 ms", "work/spring/"+rel,
                     'href="spring-cycles.png" download', 'href="scores.csv" download'):
            self.assertIn(text, page)
        with (self.out / "scores.csv").open(encoding="utf-8-sig") as f:
            rows = {r["引擎"]: r for r in csv.DictReader(f) if r["场景"] == "Spring"}
        self.assertEqual(rows["cycles"]["原图来源"], "work/spring/" + rel)
        self.assertEqual(rows["cycles"]["图像 SHA-256"], sha)
        self.assertIn("ffmpeg", rows["cycles"]["缺图或未通过原因"])
        self.assertIn("100 ms", rows["candidate"]["缺图或未通过原因"])
        self.assertTrue(rows["candidate"]["日志"].endswith("candidate/post.log"))
        self.assertFalse(any(r["热帧中位 ms"] for r in rows.values()))

    def test_missing_reason_is_local_to_one_panel_and_csv(self):
        self.record("monster", dict(scene="monster", cap=96, status="stopped", rounds=[],
                                    error="worker failed export.log"),
                    missing={"main": "主线未排票 <检查>"})
        scene = self.build("monster")
        self.assertEqual(scene["missing"]["main"], "主线未排票 <检查>")
        self.assertIn("场景导出失败", scene["missing"]["cycles"])
        page = (self.out / "index.html").read_text()
        self.assertEqual(page.count("主线未排票 &lt;检查&gt;"), 1)
        with (self.out / "scores.csv").open(encoding="utf-8-sig") as f:
            row, = (r for r in csv.DictReader(f) if r["场景"] == "Monster" and r["引擎"] == "main")
        self.assertEqual(row["缺图或未通过原因"], "主线未排票 <检查>")

    def test_texture_limit_requires_the_original_log(self):
        name = "monster-000-1-main"
        arm = dict(status="incomplete", ticket=name)
        row = dict(seed=17431, order=list(report.ROLES), arms=dict(main=arm))
        src = self.record("monster", dict(scene="monster", cap=96, status="stopped", rounds=[row]))
        ticket = src / "tickets" / name
        ticket.mkdir(parents=True)
        log = ticket / "main.log"
        log.write_text("texture command out of budget 12.6959 ms for 8640 paths")
        lease = dict(ticket=name, valid=False, files={"main.log": hashlib.sha256(log.read_bytes()).hexdigest()})
        (ticket / "lease.json").write_text(json.dumps(lease))
        self.assertIn("纹理命令 12.70 ms", self.build("monster")["missing"]["main"])
        log.write_text("NB_REVIEW_LIMIT ms=200 status=4")
        self.assertEqual(self.build("monster")["missing"]["main"], "运行票据未通过检查")

    def classroom_fixture(self, stopped):
        prior, src = self.work / "classroom-full", self.work / "classroom-visual"

        def store(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
            return report.sha256(path)

        def lease(root, label, tag, argv, valid=True):
            folder = root / "tickets" / label
            folder.mkdir(parents=True)
            log = folder / (tag + ".log")
            log.write_text("ok" if valid else "texture command out of budget 12.6959 ms")
            cy = tag == "cycles"
            return store(folder / "lease.json", dict(ticket=label, limit_s=570, held=3, valid=valid,
                         device=False, events=[], competitors=[[88, "ffmpeg"]] if cy else [],
                         files={log.name: report.sha256(log)},
                         commands=[dict(rc=0 if valid or cy else 1, log=log.name, argv=argv)]))

        target = report.load(report.HERE / "scenes.json")["classroom"]
        package = dict(run="test-run", status="package_verified", revisions={"main": "a", "candidate": "b"},
                       files={"main/production": "main-sha", "candidate/production": "candidate-sha"})
        pin = store(self.work / "package-fea703ff/checks.json", package)
        old_sha = store(prior / "scene.json", dict(environment=dict(hdri_path="old/world.hdr")))
        old = dict(scene="classroom", cap=96, target=target, source="classroom.blend", inputs={}, saved_camera={},
                   binaries=dict(main="main-sha", candidate="candidate-sha"), reference={}, blender_sha256="blend",
                   oidn_sha256="oidn", capture=dict(saved_view="Standard", sha256={"scene.json": old_sha}))
        store(prior / "summary.json", old)
        lease(prior, "classroom-000-1-cycles", "cycles", [], False)
        frame = "round-1/cycles/frame.png"
        sha = self.png(prior / frame)
        rgb = store(prior / "round-1/cycles/frame.rgb", "cycles-rgb")
        pins = {str(p.relative_to(prior)): report.sha256(p) for p in prior.rglob("*") if p.is_file()}
        seal = hashlib.sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()
        for key, value in (("CLASSROOM_PACKAGE", pin), ("CLASSROOM_INCIDENT", seal)):
            replacement = patch.object(report, key, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        arms = dict(cycles=dict(status="visual_only", timing_valid=False, png_sha256=sha, rgb_sha256=rgb))
        if not stopped:
            self.png(src / frame)
        lease(src, "classroom-000-export", "export", [])
        scene = store(src / "scene.json", dict(environment=dict(hdri_path="new/world.hdr")))
        doc = dict(old, visual_only=True, timing_valid=False, arms=arms, revisions=package["revisions"],
                   contested_sha256=pins, status="stopped" if stopped else "visual_only",
                   capture=dict(saved_view="Standard", sha256={"scene.json": scene}), rebased_scene_sha256=old_sha)
        for role in ("main", "candidate"):
            label = "classroom-000-1-" + role
            request = dict(name="classroom", out="scratch/input", tag=role + "-1", height=1080, profile="scene",
                           capture_linear=True, spp=96, seed=17431, ref=False, runs=1, chunks=1)
            lease(src, label, role, [f"/test-run/metal-pair/{role}/production", json.dumps(request)], not stopped)
            arm = arms[role] = dict(status="incomplete", ticket=label, timing_valid=False, request=request)
            dest = src / "round-1" / role
            if stopped:
                doc["error"] = "worker failed"
                self.png(dest / "first-AgX.png")  # no digest, must not be shown
                break
            arm.update(status="visual_only", png_sha256=self.png(dest / "frame.png"),
                       preview_sha256=self.png(dest / "first-AgX.png"), rgb_sha256=store(dest / "frame.rgb", role))
        if not stopped:
            lease(src, "classroom-000-1-display", "display", [])
        store(src / "summary.json", doc)
        store(self.root / "review.json", dict(classroom=dict(path=src.name, round=1)))
        return src, doc

    def test_classroom_stop_preserves_only_original_cycles(self):
        src, doc = self.classroom_fixture(True)
        scene = self.build("classroom")
        self.assertFalse(any(scene["times"].values()))
        self.assertEqual(scene["images"]["cycles"]["original"], "work/classroom-full/round-1/cycles/frame.png")
        self.assertIn("ffmpeg", scene["images"]["cycles"]["caption"])
        self.assertIn("纹理命令 12.70 ms", scene["missing"]["main"])
        self.assertIn("未启动", scene["missing"]["candidate"])
        self.assertFalse((self.out / "classroom-main.png").exists())
        with (self.out / "scores.csv").open(encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["场景"] == "Classroom"]
        self.assertEqual(len(rows), 3)
        self.assertFalse(any(r[k] for r in rows for k in ("首帧 ms", "热帧中位 ms", "进程总耗时 ms")))
        self.assertIn("classroom-full", rows[0]["票据"])
        self.assertIn("classroom-visual", rows[1]["日志"])
        (src / "tickets/classroom-000-1-main/main.log").write_text("different")
        with self.assertRaisesRegex(ValueError, "changed Classroom evidence"):
            self.build("classroom")

    def test_classroom_visual_checks_build_and_png(self):
        src, doc = self.classroom_fixture(False)
        scene = self.build("classroom")
        self.assertFalse(any(scene["times"].values()))
        self.assertTrue(scene["images"]["main"]["verified"])
        self.assertIn("Standard", scene["images"]["candidate"]["caption"])
        doc["binaries"]["main"] = "changed"
        (src / "summary.json").write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "build"):
            self.build("classroom")
        doc["binaries"]["main"] = "main-sha"
        doc["arms"]["candidate"]["png_sha256"] = "bad"
        doc["arms"]["candidate"]["preview_sha256"] = "bad"
        (src / "summary.json").write_text(json.dumps(doc))
        scene = report.describe(self.work, "classroom", "Classroom", doc["target"], {"path": src.name})
        self.assertIn("哈希不符", scene["missing"]["candidate"])
        path = src / "scene.json"
        path.write_text(json.dumps(dict(environment=dict(hdri_path="new/world.hdr"), moved=True)))
        doc["capture"]["sha256"]["scene.json"] = report.sha256(path)
        (src / "summary.json").write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "changed Classroom capture"):
            self.build("classroom")


if __name__ == "__main__":
    unittest.main()
