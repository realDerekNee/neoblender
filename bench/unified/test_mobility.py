"""Portable R27 receipts. No host commands, queues, Blender files or Metal devices."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import host_checks as hosts
import leases
import plan
import portable_refs as refs
import quality
import raw_pair
import reference_cache as cache
import references
import run
import test_r26 as fixture


AC="Now drawing from 'AC Power'\n -InternalBattery-0  93%; charging;\n"
OK=("Note: No thermal warning level has been recorded\n"
    "Note: No performance warning level has been recorded\n"
    "Note: No CPU power status has been recorded\n")
MAC=dict(machine="book",model="MacBook Pro",chip="Apple M4 Max",cpus=16,
         memory_bytes=36<<30,os="26.2",version=plan.VERSION,blender="blender-digest",oidn="oidn-digest")
REV="c"*40


class HostTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        (self.root/".gpu-queue").mkdir()
        self.exe=self.root/"Blender 5.3"/"Contents"/"MacOS"/"Blender"
        self.exe.parent.mkdir(parents=True)
        self.exe.write_bytes(b"build")
        lib=self.exe.parents[1]/"Resources/lib"
        lib.mkdir(parents=True)
        (lib/"libOpenImageDenoise.dylib").write_bytes(b"oidn")

    def register(self):
        return hosts.register(self.root/"host.json",REV,MAC,self.exe,self.root,"timing")

    def test_registration_binds_machine_os_memory_freeze_and_role(self):
        doc=self.register()
        self.assertEqual(self.register(),doc)
        def verify(host=MAC,rev=REV,role="timing"):
            return hosts.require(self.root/"host.json",rev,host,self.exe,role)
        self.assertEqual(verify(),doc)
        for k in ("os","blender","memory_bytes","oidn","machine","chip","cpus"):
            with self.assertRaises(ValueError):
                verify(dict(MAC,**{k:"changed"}))
        with self.assertRaises(ValueError):
            verify(rev="b"*40)
        with self.assertRaises(ValueError):
            verify(role="references")
        with self.assertRaises(ValueError):
            hosts.register(self.root/"host.json",REV,MAC,self.exe,self.root,"references")

    def test_version_memory_and_separate_executable_required(self):
        def probe(memory=36<<30,version=plan.VERSION):
            info='{"SPHardwareDataType":[{"machine_name":"MacBook Pro","chip_type":"Apple M4 Max","platform_UUID":"local"}]}'
            def fake(*args,**kw):
                return { "SPHardwareDataType":info, "hw.memsize":str(memory), "hw.logicalcpu":"16",
                        "kern.osversion":"25C",str(self.exe):"Blender 5.3.0\n build hash: "+version+"\n" }[
                            args[0][0] if args[0][0]==str(self.exe) else args[0][1] if args[0][-1]=="-json" else args[0][-1]]
            with patch("run.subprocess.check_output",side_effect=fake),patch("run.platform.machine",return_value="arm64"),\
                 patch("run.platform.mac_ver",return_value=("26.2",)),patch("run.sys.platform","darwin"),\
                 patch.dict("os.environ",{}):
                return run.machine_info(self.exe)
        self.assertIn("MacBook Pro",hosts.heading(probe()))
        for m,v in ((32*(1<<30)-1,plan.VERSION),(64<<30,"0123456789ab")):
            with self.assertRaises(ValueError):
                probe(m,v)

    def test_power_rejects_battery_saver_throttle_unknown_and_discharge(self):
        for mode in ("powermode 0","powermode 2"):
            self.assertTrue(hosts.power_status(AC,mode,OK,16)["ac"])
        for batt,mode,therm in [
                (AC.replace("AC Power","Battery Power"),"powermode 0",OK),
                (AC.replace("charging","discharging"),"powermode 0",OK),
                (AC,"lowpowermode 0",OK),(AC,"lowpowermode 1",OK),(AC,"powermode 1",OK),(AC,"lowpowermode 0",""),
                (AC,"",OK),(AC,"powermode 0",OK+"Thermal Warning Level: 1\n"),
                *((AC,"powermode 0",OK+key+" = "+limit+"\n") for key,limit in
                  (("CPU_Speed_Limit","95"),("CPU_Scheduler_Limit","66"),
                   ("CPU_Available_CPUs","12"),("GPU_Speed_Limit","90")))]:
            with self.subTest(batt=batt,mode=mode,therm=therm),self.assertRaises(ValueError):
                hosts.power_status(batt,mode,therm,16)

    def test_fallback_uses_ac_not_battery_settings(self):
        record=dict(settings=" sleep 1",therm=OK,batt=AC,
                    custom="Battery Power:\n lowpowermode 1\nAC Power:\n powermode 0\n")
        self.assertTrue(hosts.validate_sample(record,MAC)["ac"])
        record["custom"]="AC Power:\n powermode 1\nBattery Power:\n lowpowermode 0\n"
        with self.assertRaises(ValueError):
            hosts.validate_sample(record,MAC)

    def test_ticket_preserves_power_and_rejects_bad_end_or_tamper(self):
        reg=self.register()
        q=leases.Queue(self.root,registration=reg)
        def issue(tag,after):
            with patch("leases.competitors",return_value=[]),patch("leases.device_messages",return_value=[]),\
                 patch("host_checks.subprocess.check_output",side_effect=[AC,"powermode 0",OK,AC,"powermode 0",after]):
                with q.take(tag) as t:
                    t.meta["commands"].append(dict(start=time.time(),end=time.time()))
        issue("pair",OK)
        valid=plan.data(q.dir/"pair/lease.json")
        hosts.check_ticket(valid,reg)
        self.assertEqual([r["stage"] for r in valid["power"]],["before","after"])
        with self.assertRaises(ValueError):
            hosts.check_ticket(valid,dict(reg,revision="a"*40))
        valid["power"][0]["batt"]=AC.replace("AC","Battery")
        with self.assertRaises(ValueError):
            hosts.check_ticket(valid,reg)
        with self.assertRaises(ValueError):
            issue("drop",OK+"CPU_Speed_Limit = 88\n")
        bad=plan.data(q.dir/"drop/lease.json")
        self.assertFalse(bad["valid"])
        self.assertIn("88",bad["power"][-1]["therm"])
        self.assertFalse(q.lock.exists())

    def test_mini_uses_installed_context_manager(self):
        client=self.root/"neoblender-renderer/tools/gpu_lock.py"
        client.parent.mkdir(parents=True)
        client.write_text("from contextlib import contextmanager\n"
                          f"LOCK={str(self.root/'.gpu-bench.lock')!r}\nQDIR={str(self.root/'.gpu-queue')!r}\n"
                          "@contextmanager\ndef gpu_lock():\n    yield\n")
        reg=hosts.register(self.root/"host.json",REV,dict(MAC,model="Mac mini"),self.exe,self.root,"references")
        with patch("leases.lease",side_effect=AssertionError):
            with leases.registered_lease(self.root/".gpu-bench.lock",reg):
                pass


class TransferTests(unittest.TestCase):
    def setUp(self):
        fx=fixture.Progressive()
        self.fx=fx
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        self.rev=REV
        self.dest=fx.root/"imported"
        self.reg=dict(host=MAC,revision=REV,role="timing",queue_root=str(fx.root),fifo="shared-pid")
        self.opts=run.arguments(["import-references","--from-cache",str(fx.cache),
                                 "--reference-cache",str(self.dest),"--only",refs.PHONE])
        self.opts.registration=self.reg
        self.opts.output=self.opts.assets=fx.root
        self.plan=plan.sequence()

    def entry(self,job=refs.PHONE):
        source,_,_=self.fx.build(job)
        ctx=self.fx.frame(job)
        target=cache.Entry(self.dest,ctx,MAC)
        return source,ctx,target

    def test_only_three_metadata_fields_travel(self):
        fx=self.fx
        count=0
        for job in self.plan["development"]:
            for frame in plan.quality_frames(job):
                ctx=fx.frame(job["id"],frame)
                src=cache.fingerprint(ctx,fx.machine)
                dest=cache.fingerprint(ctx,MAC)
                self.assertNotEqual(src,dest)
                self.assertEqual(refs.validate_keys(dest,src),src["studio"])
                for key in src:
                    if key=="studio":
                        continue
                    with self.assertRaises(ValueError):
                        refs.validate_keys(dest,dict(src,**{key:"drift"}))
                for key in ("version","blender","oidn","additional"):
                    with self.assertRaises(ValueError):
                        refs.validate_keys(dest,dict(src,studio=dict(src["studio"],**{key:"drift"})))
                count+=1
        self.assertEqual(count,32)

    def test_cross_host_transfer_revalidates_raw_and_replays_local_gpu(self):
        src,ctx,dest=self.entry()
        def files():
            return {p.relative_to(src.path):plan.digest(p) for p in src.path.rglob("*") if p.is_file()}
        before=files()
        receipt=refs.transfer(self.fx.cache,dest,ctx,src.key)
        self.assertEqual(before,files())
        self.assertEqual(receipt["source_key"],src.key)
        self.assertEqual(receipt["source_host"]["machine"],"one")
        self.assertEqual(receipt,refs.transfer(self.fx.cache,dest,self.fx.frame(refs.PHONE)))
        self.assertEqual(plan.digest(src.manifest),plan.digest(dest.path/"source-manifest.json"))
        out=self.fx.root/"timed"
        (out/"tickets").mkdir(parents=True)
        local=self.fx.frame(refs.PHONE)
        local.queue.local_devices=["new Metal"]
        local.out=out/refs.PHONE/"000"
        local.out.mkdir(parents=True)
        dest.load(local,self.fx.boxes,materialize=True)
        self.assertEqual(local.identity["devices"],["new Metal"])
        self.assertEqual(quality.reference_evidence(local.job,0,out)[0]["transport"]["devices"],["test"])
        self.assertEqual(plan.data(local.out/"v2.json")["imported"]["source_key"],src.key)
        with self.assertRaises(ValueError):
            local.bind_transport(dict(local.identity,devices=["different"]))
        (dest.path/"source-manifest.json").write_text("{}")
        with self.assertRaises((KeyError,ValueError)):
            dest.load(self.fx.frame(refs.PHONE),self.fx.boxes)

    def test_instance_transfer_binds_only_device_names(self):
        src,ctx,dest=self.entry("lone-monk")
        refs.transfer(self.fx.cache,dest,ctx)
        value=ctx.identity
        local=refs.timing_identity(value,["Metal B"])
        self.assertEqual(value["transport"]["devices"],["test"])
        self.assertEqual(local,dict(value,transport=dict(value["transport"],devices=["Metal B"])))
        with self.assertRaises(ValueError):
            refs.timing_identity(value,["CPU"])

    def test_hash_failures_and_unbound_files_leave_no_destination(self):
        src,ctx,dest=self.entry()
        with self.assertRaises(ValueError):
            refs.transfer(self.fx.cache,dest,ctx,"e"*64)
        for path in (src.path/"pair.npz",src.folder/"reference.png",
                     next(src.tickets.glob("*/lease.json")),next(src.tickets.glob("*/cycles.log"))):
            buf=path.read_bytes()
            path.write_bytes(buf+b"X")
            with self.subTest(file=path),self.assertRaises(ValueError):
                refs.transfer(self.fx.cache,dest,ctx)
            self.assertFalse(dest.path.exists())
            path.write_bytes(buf)
        meta=plan.data(src.manifest)
        meta["files"]["../unsafe"]="f"*64
        plan.write(src.manifest,meta)
        with self.assertRaises(ValueError):
            refs.transfer(self.fx.cache,dest,ctx)
        self.assertFalse(dest.path.exists())

    def fake_generation(self,opts,plan_data,revision,host):
        self.assertNotEqual(opts.reference_cache,self.fx.cache)
        self.assertEqual(opts.only,["phone_dark"])
        ctx=self.fx.frame(refs.PHONE)
        self.fx.queue.registration=self.reg
        worker=ctx.bg
        def record(ticket,*a,**kw):
            start=time.time()
            receipt=worker(ticket,*a,**kw)
            ticket.meta["commands"][-1].update(start=start,end=time.time())
            return receipt
        ctx.bg=record
        with patch("host_checks.subprocess.check_output",side_effect=[AC,"powermode 0",OK]*24):
            cache.prepare(ctx,cache.Entry(opts.reference_cache,ctx,host),host,revision,self.fx.boxes)

    def test_phone_is_independent_mandatory_and_pinned_on_resume(self):
        self.entry()
        refs.import_entries(self.opts,self.plan,MAC)
        args=(self.opts,self.plan,REV,self.reg)
        with self.assertRaisesRegex(ValueError,"phone-check"):
            refs.require_phone(*args)
        with patch.object(references,"generate",side_effect=self.fake_generation) as calls:
            proof=refs.phone_check(*args)
            self.assertEqual(proof,refs.require_phone(*args))
            self.assertEqual(proof,refs.phone_check(*args))
            self.assertEqual(calls.call_count,1)
        self.assertTrue(proof["comparison"]["above_floor"])
        self.assertEqual(proof["comparison"]["sse"],0)
        with self.assertRaises(ValueError):
            refs.validate_gate(dict(proof,comparison=raw_pair.psnr_stats(7803,1200)),self.reg)
        with self.assertRaises(ValueError):
            refs.validate_gate(proof,dict(self.reg,role="references"))
        self.assertNotEqual(proof["local"]["key"],proof["imported"]["source_key"])
        _,_,_,generated=refs.phone_inputs(*args)
        (generated.folder/"reference.png").write_bytes(b"damaged")
        with self.assertRaises((ValueError,OSError)):
            refs.require_phone(*args)

    def test_r27_phone_is_reverified_without_generating_or_editing_the_old_proof(self):
        self.entry()
        refs.import_entries(self.opts,self.plan,MAC)
        self.reg["revision"]=refs.R27
        args=(self.opts,self.plan,refs.R27,self.reg)
        with patch.object(references,"generate",side_effect=self.fake_generation):
            old=refs.phone_check(*args)
        _,_,first,generated=refs.phone_inputs(*args)
        witness=first.reference_cache/"phone-check.json"
        before=plan.digest(witness)
        new=(self.opts,self.plan,REV,dict(self.reg,revision=REV))
        with patch.object(references,"generate",side_effect=AssertionError("unexpected GPU")):
            with self.assertRaisesRegex(ValueError,"phone-check"):
                refs.require_phone(*new)
            proof=refs.phone_check(*new)
            self.assertEqual(proof,refs.require_phone(*new))
            self.assertEqual(proof["verified_from"]["sha256"],before)
            self.assertEqual(plan.digest(witness),before)
            for k in ("imported","local","comparison","devices"):
                self.assertEqual(proof[k],old[k])
            plan.write(witness,dict(old,revision=REV))
            with self.assertRaisesRegex(ValueError,"witness changed"):
                refs.require_phone(*new)
            plan.write(witness,old)
            (generated.path/"pair.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"changed R26"):
                refs.phone_check(*new)

    def test_exact_40_db_persists_refusal(self):
        self.entry()
        refs.import_entries(self.opts,self.plan,MAC)
        args=(self.opts,self.plan,REV,self.reg)
        stats=raw_pair.psnr_stats(7803,1200)
        with patch.object(references,"generate",side_effect=self.fake_generation),\
             patch.object(refs,"compare_phone",return_value=dict(comparison=stats)):
            with self.assertRaisesRegex(ValueError,"STOP"):
                refs.phone_check(*args)
            with self.assertRaisesRegex(ValueError,"STOP"):
                refs.require_phone(*args)

    def test_mini_generates_only_film_and_lone_monk_without_other_stills(self):
        opts=self.opts
        opts.reference_cache=self.dest
        opts.registration=dict(self.reg,role="references",host=dict(MAC,model="Mac mini"))
        opts.only=["film","lone-monk"]
        calls=[]
        def prepare(ctx,*a):
            calls.append(ctx.label)
            ctx.boxes=self.fx.boxes
            return dict(history=[dict(per_arm=256)],psnr=dict(full=dict(db=44)))
        with patch.object(references,"prepare",side_effect=prepare),\
             patch("shutil.disk_usage") as usage:
            usage.return_value.free=100*run.GIB
            references.generate(opts,self.plan,REV,opts.registration["host"])
        self.assertEqual(calls,["lone-monk-000"]+[f"film-{f:03d}" for f in range(0,181,10)])
