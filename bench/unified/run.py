#!/usr/bin/env python3
"""Registered-host R27b runner. plan, verify and summary never render."""
import argparse
from copy import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from plan import (HERE, INTEGRATED, ROOT, VERSION, FRESH, check, checksum,
                  data, digest, read, samples, sequence, write, clean_env,
                  quality_frames, film_transport, FILM_SAMPLES, FILM_NOTE)
import audit
import host_checks
import memory_checks
import portable_refs
import still_build
import oidn_commands
import cycles_policy
import references
import recovery
import reuse_r27
import reference_cache
from engine import Frame, flags
from leases import Queue, StopDevice, WorkerInterrupted, budget
from quality import measure, result, measurement_hash

EXE=Path("/Applications/Blender.app/Contents/MacOS/Blender")
PAYLOAD=["neoblender","libnbmesh.dylib","libnbplanes.dylib"] + [
    "examples/"+s for s in ("physics_audit","production","gpu_bench","volume_ir","volume_frames","instanced")]
GIB=1<<30


def source_tree():
    meta=data(ROOT/"KIT.json")
    check(re.fullmatch(r"[a-f0-9]{40}",meta["revision"]),"wrong source id")
    for key,value in meta["sha256"].items():
        check(digest(ROOT/key)==value,"source changed "+key)
    for folder in ("bench","neoblender_bridge","crates"):
        for p in (ROOT/folder).rglob("*"):
            if p.is_file() and p.name not in (".DS_Store",) and "__pycache__" not in p.parts:
                check(str(p.relative_to(ROOT)) in meta["sha256"],"unregistered file "+str(p))
    return meta["revision"]


def check_assets(assets):
    expected=data(HERE/"assets.json")
    for path,sha in expected.items():
        local=(assets/path).resolve(strict=True)
        check(local.is_relative_to(assets.resolve()) and digest(local)==sha,"input mismatch "+path)
    for job in sequence()["development"]:
        for field in ("source","blend","ir"):
            if field in job:
                check(expected[job[field]]==job[field+"_sha256"], "wrong development source")
    return checksum(expected)


def build_info():
    bins=reuse_r27.verify_files(ROOT/"target/release",PAYLOAD)
    check(data(ROOT/"target/r27-build.json")==dict(binary=bins,revision=source_tree(),metal=still_build.inspect()),
          "different build, toolchain or Apple Silicon host")
    return bins


def machine_info(exe):
    check(sys.platform=="darwin" and platform.machine()=="arm64","native macOS ARM required")
    def call(*args):
        return subprocess.check_output(args,text=True,env=clean_env(),timeout=30)
    info,=json.loads(call("/usr/sbin/system_profiler","SPHardwareDataType","-json"))["SPHardwareDataType"]
    uid=info.get("platform_UUID") or info.get("serial_number")
    check(uid and info.get("machine_name") and info.get("chip_type"),"missing Apple Silicon identity")
    memory=int(call("/usr/sbin/sysctl","-n","hw.memsize"))
    check(memory>=32*GIB,"need 32 GiB")
    cpus=int(call("/usr/sbin/sysctl","-n","hw.logicalcpu"))
    check(cpus>0,"unknown CPU count")
    sdk=call(str(exe),"--version")
    check(re.search(r"^Blender 5\.3\.0(?:\s|$)",sdk) and re.search(r"build hash:\s*"+VERSION+r"\b",sdk),
          "Blender must be 5.3.0 "+VERSION)
    oidn=exe.resolve().parents[1]/"Resources/lib/libOpenImageDenoise.dylib"
    check(oidn.is_file(),"missing bundled OIDN")
    os.environ["UNIFIED_OIDN_FILE"]=str(oidn)
    return dict(memory_bytes=memory,cpus=cpus,os_build=call("/usr/sbin/sysctl","-n","kern.osversion").strip(),
                model=info["machine_name"],chip=info["chip_type"],machine=checksum(uid),
                os=platform.mac_ver()[0],version=VERSION,blender=digest(exe),oidn=digest(oidn))


REGISTRATION=ROOT/"target/r27-host.json"


def timing_preflight(options,plan,revision,machine):
    reg=host_checks.require(REGISTRATION,revision,machine,options.blender,"timing")
    proof=portable_refs.require_phone(options,plan,revision,reg)
    return reg,proof


def pending_path(output,job):
    # A pending job must not create a measurement folder or consume a ticket.
    return output/"pending"/(job["id"]+".json")


def read_pending(output,job,identity):
    path=pending_path(output,job)
    row=data(path)
    labels={f"{job['id']}-{index:03}" for index in quality_frames(job)}
    missing=row.get("missing")
    check(not path.is_symlink() and row.get("run")==identity and row.get("job")==checksum(job)
          and row.get("reason")=="待参考" and isinstance(missing,list) and missing
          and all(isinstance(x,str) and x in labels for x in missing) and len(set(missing))==len(missing),
          "invalid pending reference record for "+job["id"])
    return row


def ready_jobs(options,plan,machine,identity):
    # The immutable cache manifest is published last. Frame.reference still
    # verifies the key, source and both streams before any timed work.
    ready=[]
    for job in references.selected(plan,None):
        if options.stills_only and job["frames"]!=1:
            continue
        path=pending_path(options.output,job)
        if path.exists():
            read_pending(options.output,job,identity)
        folder=options.output/job["id"]
        if folder.exists():
            check(not path.exists(),"ambiguous prior job "+job["id"])
            ready.append(job)  # execute checks for complete or failed receipts
            continue
        missing=references.missing_entries(options,[job],machine)
        if missing:
            path.parent.mkdir(exist_ok=True)
            write(path,dict(run=identity,job=checksum(job),reason="待参考",missing=missing))
            print(job["id"],"待参考",*missing,flush=True)
        else:
            ready.append(job)
    return ready


def card(output,plan,identity):
    records=[]
    for kind in ("development","holdout"):
        for job in plan[kind]:
            folder=output/job["id"]
            answer=dict(ratio=None,quality=False,reason="not run")
            if (folder/"failure.json").exists():
                answer["reason"]=data(folder/"failure.json")["error"]
            elif (folder/"done.json").exists():
                try:
                    answer=result(job,output,identity)
                except Exception as e:
                    answer["reason"]="invalid evidence "+str(e)
            elif folder.exists():
                answer["reason"]="incomplete"
            elif pending_path(output,job).exists():
                pending=read_pending(output,job,identity)
                answer.update(reason=pending["reason"],missing=pending["missing"])
            try:
                limits=budget(output,job["id"])
                if limits["violations"]:
                    answer.update(quality=False,ratio=None)
                    if answer["reason"] in ("ok",""):
                        answer["reason"]=limits["violations"][0]["reason"]
                if answer["quality"]:
                    check(limits["metal_ms"]==answer["max_command_ms"] and limits["held_s"] is not None,
                          "incomplete R27 budget records")
            except (OSError,KeyError,TypeError,ValueError) as e:
                limits={}
                answer.update(quality=False,ratio=None,reason="invalid budget evidence "+str(e))
            if job["frames"]>1:
                answer.update(quality_scope=FILM_NOTE,planned_quality_frames=list(quality_frames(job)),
                              planned_timed_frames=job["frames"],temporal_step=10,external_release=False)
            progress=output/"holdout-progress"/(job["id"]+".json")
            if progress.is_file():
                answer["reference_progress"]=data(progress)
            records.append(dict(group=kind,scene=job["id"],timed_cap=job["cycles"],budget=limits,**answer))
    return records


def publish(output,plan,run):
    rows=card(output,plan,checksum(run))
    physical=audit.receipt(output,checksum(run))
    if not physical:
        for item in rows:
            if item["quality"]:
                item.update(ratio=None,quality=False,reason="awaiting Metal physical checks")
    dev=rows[:14]
    internal=[r for r in dev if r["scene"] not in ("racing-car","lone-monk","barcelona-pavilion","scanlands")]
    check(len(internal)==10,"incomplete internal list")
    host=run.get("host",{})
    mode=run.get("mode","primary")
    rejected=memory_checks.export_list(output,plan,run)
    doc=dict(mode=mode,memory_skips=sorted(rejected),revision=run["revision"],host=host,phone_check=run.get("phone_check"),cycles_protocol=cycles_policy.POLICY,scenes=rows,physical=physical,all_won=all((r["ratio"] or 0)>=1 for r in rows),
             film_scope=FILM_NOTE,groups={},
             interrupted=[str(p.relative_to(output)) for p in sorted((output/"interrupted").glob("*/*/interruption.json"))])
    for name,group in [("internal10",internal),("development14",dev),("sealed4",rows[14:])]:
        ok=[r for r in group if r["ratio"] is not None]
        metrics=dict(qualified=len(ok),size=len(group),at_least_parity=sum(r["ratio"]>=1 for r in ok))
        if len(ok)==len(group):
            worst=min(group,key=lambda x:x["ratio"])
            metrics.update(geomean=math.exp(sum(math.log(x["ratio"]) for x in group)/len(group)),
                           worst=worst["scene"],minimum=worst["ratio"])
        doc["groups"][name]=metrics
    if mode=="supplement":
        doc["scenes"]=[row for row in rows if row["scene"] in run["supplement_jobs"]]
        rows=doc["scenes"]
        doc.update(groups={},all_won=False,supplement_of=run["supplement_of"])
    write(output/"SCORES.json",doc)
    header=host_checks.heading(host) if "memory_bytes" in host else "unregistered"
    psnr=run.get("phone_check",{}).get("comparison",{})
    phone_db="—" if not psnr else ("∞" if not psnr["sse"] else f'{psnr["db"]:.6f} dB')
    if mode=="supplement":
        header="内存补测，独立计时 · "+header
    lines=["# R27b · "+header+" · "+run["revision"],"",
           "R27 试跑全部保留。因脚本报错和机器环境不干净重新冻结，与成绩高低无关。无论结果好坏，正式成绩均以 R27b 为准。","",
           f'中断作废并单独留档 {len(doc["interrupted"])} 次。清单见 SCORES.json 的 interrupted。',"",
           "Blender 5.3.0 "+VERSION+"。计时全程绑定同一台登记机器。跨机仅导入参考，Phone 双路参考与跨机整图须分别超过 40 dB。","",
           "Phone 跨机整图 PSNR 为 "+phone_db+"。来源机器和原键见每个导入帧的 v2.json。","",
           "笔记本计时票须接交流电，关闭低电量模式，全程检查降频。每票供电与温度原始记录随 lease.json 保存。","",
           "Metal 物理检查"+("通过" if physical else "未通过或缺测")+"。","",
           "旧版固定样本原色方便与前几轮直接比较。改用双方降噪后成片，避免把滤波差异当成噪声或锐度优势，并计入 Cycles 正常自适应的节时。","",
           "R27b 保持默认自适应及 Accurate 双辅助图降噪计时。两路原色参考合计从上限四倍、至少 512 样本起步，独立累加至整图显示域 PSNR 严格高于 40 dB。","",
           "六秒片"+FILM_NOTE+"。F000 至 F180 每隔 10 帧验一帧。时序误差比较相邻抽样帧，间隔 10 帧。"
           "计时包含全部 181 帧。短片及含短片的汇总仅供内部使用，补齐其余 162 帧画质后再对外发布。","",
           "表中未认证的计时仅供诊断。设备复核列出 Neo 渲染阶段的最长命令，OIDN 单独列出。两者均包含源码复跑，均须低于 100 ms。","",
           "Blender 5.3.0 "+VERSION+" · 时间单位为毫秒。热帧按种子取中位数，动画为完整逐帧渲染时间之和，不含编码。","","|场景|Cycles 首帧|Neo 首帧|Cycles 热帧|Neo 热帧|线性通过|细节框通过|同质倍数|状态|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        def ms(key):
            return f"{row[key]:.2f}" if key in row else "—"
        def fraction(num,den):
            return f"{row[num]}/{row[den]}" if num in row else "—"
        ratio="—" if row["ratio"] is None else f"{row['ratio']:.3f}×"
        reason=row["reason"].replace("|","/").replace("\n"," ")[:220]
        if "quality_scope" in row:
            reason+=" · "+row["quality_scope"]
        lines.append("|"+"|".join([row["scene"],ms("cycles_first"),ms("neo_first"),ms("cycles_hot"),
                                  ms("neo_hot"),fraction("linear","quality_pairs"),fraction("joint","boxes"),
                                  ratio,reason])+"|")
    lines.extend(["","## 独立参考与设备复核","",
                  "|场景|参考每颗样本|最低 PSNR dB|渲染最长命令 ms|原生复核结果|",
                  "|---|---:|---:|---:|---|"])
    for row in rows:
        db=row.get("ref_min_db")
        ref=str(row["ref_spp"]//2) if "ref_spp" in row else "—"
        if row.get("ref_spp_max")!=row.get("ref_spp"):
            ref+="–"+str(row["ref_spp_max"]//2)
        psnr=("∞" if db is None else f"{db:.3f}") if "ref_min_db" in row else "—"
        peak=f'{row["max_command_ms"]:.6f}' if "max_command_ms" in row else "—"
        replay="、".join(f"{key} {n}" for key,n in row.get("source_verdicts",{}).items())
        lines.append("|"+"|".join([row["scene"],ref,psnr,peak,replay or "—"])+"|")
    lines.extend(["","## 同票请求与硬限制","",
                  "列出新票中最长的持锁时间和 Neo 已返回的最长 Metal 命令。含失败票和源码复跑，排队与旧参考缓存不计。"
                  "未记录时显示 —。watchdog 表示为释放锁已提前中止，无分，未降采样上限。","",
                  "|场景|双方请求上限|最长票 s|渲染最长命令 ms|超限或提前中止的票|",
                  "|---|---:|---:|---:|---|"])
    for row in rows:
        info=row["budget"]
        def fmt(k):
            return "—" if info.get(k) is None else f"{info[k]:.6f}"
        issues=[v["ticket"]+" "+v["reason"]+" "+v.get("worker","") for v in info.get("violations",[])]
        lines.append("|"+"|".join([row["scene"],str(row["timed_cap"]),fmt("held_s"),fmt("metal_ms"),
                                   "、".join(issues) or "—"])+"|")
    lines.extend(["","## 计时票内存","",
                  "表中为单进程峰值和含 Metal 编译服务的合计峰值，单位 GiB。逐票起止压力等级、Swapouts 和进程明细见 lease.json。内存废票另存，连续或累计两张均跳过。","",
                  "|场景|Cycles|Neo|合计峰值|内存废票|","|---|---:|---:|---:|---:|"])
    for row in rows:
        mem=row["budget"].get("memory",{})
        values=[f"{mem[key]/GIB:.3f}" if mem.get(key) else "—" for key in ("cycles","neo","combined")]
        attempts=memory_checks.rejections(output,row["scene"],checksum(run))
        lines.append("|"+"|".join([row["scene"],*values,str(len(attempts))])+"|")
    if mode=="supplement":
        lines.extend(["","本表仅列 Mac mini 独立补测，不合并 MacBook 计时，不计算跨机总分。"])
    oidn_commands.append_report(lines,rows)
    lines.extend(["","逐窗 PSNR 见各帧 reference.json，原生逐像素复核见对应源码票的 pixels.json。"
                  "完全相同记 exact，在独立参考噪声内记 noise-bounded。",""])
    for key,g in doc["groups"].items():
        note=f"\n{key} 通过 {g['qualified']}/{g['size']}，同质不慢于 Cycles 共 {g['at_least_parity']} 项"
        if "geomean" in g:
            note+=f"，几何平均 {g['geomean']:.3f}×，最慢 {g['worst']} {g['minimum']:.3f}×"
        if key in ("internal10","development14"):
            note+="，短片"+FILM_NOTE
        lines.append(note+"。")
    for row in rows:
        if "reference_progress" in row:
            p=row["reference_progress"]
            last=p.get("last") or {}
            db=last.get("full",{}).get("db")
            lines.append(f'{row["scene"]} 参考持锁 {p.get("reference_held_s",0):.1f} / 5400 秒，'
                         f'已完成每路 {last.get("per_arm",0)} 样本，双路 PSNR {db if db is not None else "—"} dB。')
    (output/"SCORES.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(doc["groups"]),flush=True)


def measure_pair(ctx,seed,previous,output,run):
    """A memory rejection requeues the whole pair in a fresh scratch directory."""
    while True:
        try:
            return measure(ctx,seed,previous)
        except memory_checks.Discard:
            tag=ctx.label+f"-pair{seed}"
            memory_checks.record_failure(output,ctx.job["id"],tag,checksum(run),run["registration"])
            # Preserve the raw reference, active layer exports and all camera controls.
            # Neither of the discarded workers' output paths can be read on retry.
            ctx=copy(ctx)
            ctx.temp=Path(tempfile.mkdtemp(dir=ctx.temp,prefix="retry-"))
            ctx.cfg=dict(ctx.cfg,scratch=str(ctx.temp))
            ctx.env=flags(ctx.temp)


def run_job(job,assets,output,queue,run,exe):
    source=assets/job["source"]
    if "size_bytes" in job:
        check(source.stat().st_size==job["size_bytes"],"held project size mismatch")
    sha=digest(source)
    check(sha==job.get("source_sha256",sha),"changed scene")
    base=output/job["id"]
    write(base/"input.json",dict(run=checksum(run),source=sha,job=checksum(job)))
    boxes=None
    previous={}
    anchor=None
    sampled=quality_frames(job)
    for f in range(job["frames"]):
        queue.check_space()
        out=base/f"{f:03}"
        out.mkdir()
        with tempfile.TemporaryDirectory(dir=output/".scratch",prefix=job["id"]+"-") as tmp:
            ctx=Frame(job,f,out,Path(tmp),queue,exe,assets)
            cache=run.get("reference_cache") if "size_bytes" not in job else None
            if f in sampled:
                if "size_bytes" in job:
                    recovery.holdout_reference(ctx,output,run,sha)
                else:
                    ctx.reference(boxes,run["host"],Path(cache) if cache else None)
                boxes=ctx.boxes
                if not f:
                    anchor=ctx.identity
            else:
                ctx.bind_transport(film_transport(anchor,f))
            for seed in job["seeds"]:
                previous[seed]=measure_pair(ctx,seed,previous.get(seed),output,run)
    check(digest(source)==sha,"scene changed while running")
    result(job,output,checksum(run))
    write(base/"done.json",dict(completed=time.time(),measurements=measurement_hash(base)))


def select_stage(options,plan,run):
    if options.action=="suite":
        return plan["development"],options.assets
    check(options.freeze and options.freeze==run["revision"]==run["freeze"],"same predeclared freeze required")
    check(options.holdouts is not None,"--holdouts required")
    check((options.output/"physical.json").is_file(), "missing physical test receipts")
    stills=[job for job in plan["development"] if job["frames"]==1]
    check(len(stills)==len({j["id"] for j in stills})==13,"expected thirteen development stills")
    identity=checksum(run)
    for job in stills:
        root=options.output/job["id"]
        if pending_path(options.output,job).exists():
            check(not root.exists(),"ambiguous pending still "+job["id"])
            read_pending(options.output,job,identity)
        elif (root/"failure.json").exists():
            failure=data(root/"failure.json")
            check(failure.get("run")==identity and failure.get("job")==checksum(job)
                  and isinstance(failure.get("error"),str) and failure["error"].strip()
                  and not (root/"done.json").exists(),"missing bound failure reason for "+job["id"])
        else:
            check((root/"done.json").is_file(),"missing still result or reason for "+job["id"])
            result(job,options.output,identity)
    return plan["holdout"],options.holdouts


def execute(options,plan,revision,assets,binaries):
    out=options.output
    check(options.freeze is None or options.freeze==revision,"freeze id mismatch")
    check(options.action in ("suite","supplement") or (out/"run.json").is_file(),"missing development run")
    # The upstream instance receipt checker reads this option in the parent.
    # Bind it to the same policy as its sanitized child environment.
    os.environ["NB_INSTANCED_DETAIL"]="0"
    machine=machine_info(options.blender)
    registration,phone=timing_preflight(options,plan,revision,machine)
    binding=dict(registration=registration,phone_check=phone,film_quality_frames=list(FILM_SAMPLES),
                 disk_gib=dict(start=options.start_free_gib,ticket=options.ticket_free_gib),
                 reference_cache=str(options.reference_cache),revision=revision,freeze=options.freeze,suite=checksum(plan),assets=assets,binaries=binaries,
                 host=machine,flags=FRESH,cycles_protocol=cycles_policy.POLICY,camera=dict(
                     policy="cycles_half_v1", cap="timed", step=16))
    supplement=options.action=="supplement"
    binding["mode"]="supplement" if supplement else "primary"
    if supplement:
        todo=memory_checks.supplement(options.memory_list,plan,revision,machine)
        binding.update(supplement_of=digest(options.memory_list),supplement_jobs=[j["id"] for j in todo])
        if any("size_bytes" in j for j in todo):
            check(options.holdouts is not None,"--holdouts required for a sealed supplement")
    if (out/"run.json").exists():
        run=data(out/"run.json")
        check({k:run[k] for k in binding}==binding,"mixed hosts, frozen identity, sources or binaries")
    else:
        check(not any(x.name!=".owner" for x in out.iterdir()),"output directory not empty")
        check(shutil.disk_usage(out).free>=options.start_free_gib*GIB,
              f"Run requires {options.start_free_gib} GiB free before the first ticket")
        run=dict(binding,started=time.time())
        write(out/"run.json",run)
    check(not (out/"STOP.json").exists(),"device stop recorded, inspect tickets")
    if supplement:
        dev=[j for j in todo if "size_bytes" not in j]
        jobs=ready_jobs(options,{"development":dev},machine,checksum(run))
        jobs.extend(j for j in todo if "size_bytes" in j)
        assets_dir=options.assets
    else:
        jobs,assets_dir=select_stage(options,plan,run)
    if options.action=="suite":
        jobs=ready_jobs(options,plan,machine,checksum(run))
    queue=Queue(out,minimum=options.ticket_free_gib*GIB,registration=registration)
    queue.local_devices=phone["devices"]
    queue.track_interruption=True
    queue.check_space()
    (out/".scratch").mkdir(exist_ok=True)
    try:
        if not (out/"physical.json").exists():
            if list((out/"tickets").glob("audit-*")):
                recovery.archive(out,"audit",checksum(run))
            try:
                audit.run(ROOT/"target/release/examples/physics_audit",out,checksum(run),queue)
            except (WorkerInterrupted,KeyboardInterrupt) as exc:
                recovery.archive(out,"audit",checksum(run),cause=str(exc))
                raise
            except Exception as exc:
                recovery.stop(out,exc)
                publish(out,plan,run)
                raise
        if (out/"pending").is_dir():
            publish(out,plan,run)
        for job in jobs:
            inputs=options.holdouts if "size_bytes" in job else assets_dir
            try:
                recovery.run_scene(job,inputs,options,queue,run,run_job)
            except StopDevice as exc:
                recovery.stop(out,exc)
                raise
            finally:
                publish(out,plan,run)
    except StopDevice as exc:
        recovery.stop(out,exc)
        raise


def arguments(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["plan","verify","suite","holdout","supplement","summary","stamp","register","references","import-references","phone-check"])
    parser.add_argument("--assets",type=Path,default=ROOT/"inputs")
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    parser.add_argument("--blender",type=Path,default=EXE)
    parser.add_argument("--freeze",help="Full predeclared code commit, required from the first ticket for holdout eligibility")
    parser.add_argument("--holdouts",type=Path)
    parser.add_argument("--start-free-gib", type=int, default=20, help="initial free space in GiB (20)")
    parser.add_argument("--ticket-free-gib", type=int, default=10, help="per-ticket free space in GiB (10)")
    parser.add_argument("--reference-cache",type=Path,default=reference_cache.DEFAULT)
    parser.add_argument("--role",choices=("timing","references"),help="role of this registered kit")
    parser.add_argument("--queue-root",type=Path,help="directory containing the existing shared .gpu-queue")
    parser.add_argument("--from-cache",type=Path,help="read-only v2 source cache")
    parser.add_argument("--memory-list",type=Path,help="MacBook MEMORY-ONLY.json for a separate mini run")
    parser.add_argument("--source-keys",type=Path,help="pinned source keys for the original 32 references")
    parser.add_argument("--stills-only",action="store_true",help="publish or time the 13 stills independently")
    parser.add_argument("--only",nargs="+",help="optional development IDs for generation/import")
    parser.add_argument("--max-rounds",type=int,help="explicit pause after this many balanced rounds, no score on pause")
    opt=parser.parse_args(argv)
    if opt.stills_only and (opt.only or opt.action not in ("references","suite")):
        parser.error("--stills-only applies to references or suite, without --only")
    if opt.only and opt.action not in ("references","import-references"):
        parser.error("--only is for reference generation/import")
    if opt.max_rounds is not None and opt.action!="references":
        parser.error("--max-rounds applies to references only")
    if (opt.action=="supplement") != (opt.memory_list is not None):
        parser.error("supplement requires --memory-list, which cannot be used in a primary run")
    if opt.action=="register":
        if not (opt.role and opt.queue_root):
            parser.error("register requires --role and --queue-root")
    elif opt.role or opt.queue_root:
        parser.error("only register can set the role and shared FIFO")
    if opt.action=="import-references":
        if not opt.from_cache:
            parser.error("import-references requires --from-cache")
    elif opt.from_cache or opt.source_keys:
        parser.error("use import-references to read a foreign cache")
    if opt.max_rounds is not None and opt.max_rounds<1:
        parser.error("--max-rounds must be positive")
    if not (1 <= opt.ticket_free_gib <= opt.start_free_gib):
        parser.error("require 1 <= --ticket-free-gib <= --start-free-gib")
    return opt


def main():
    opt=arguments()
    for key in ("assets","output","blender","holdouts","reference_cache","from_cache","source_keys","queue_root","memory_list"):
        if getattr(opt,key) is not None:
            setattr(opt,key,getattr(opt,key).resolve())
    plan=sequence()
    if opt.action=="plan":
        for k,rows in plan.items():
            for j in rows:
                print(k,j["id"],j["frames"],len(j["seeds"]),len(samples(j)), "quality",len(quality_frames(j)), "cap", j["cycles"], "raw floor 2 x", j["ref"]//2)
        return
    if opt.action=="summary":
        os.environ["NB_INSTANCED_DETAIL"]="0"
        run=data(opt.output/"run.json")
        check(run.get("cycles_protocol")==cycles_policy.POLICY and run["suite"]==checksum(plan)
              and run["revision"]==source_tree(),"mixed scorecard")
        portable_refs.validate_gate(run["phone_check"],run["registration"])
        check(run["registration"]["host"]==run["host"] and run["registration"]["revision"]==run["revision"],
              "scorecard registration mismatch")
        publish(opt.output,plan,run)
        return
    revision=source_tree()
    if opt.action=="stamp":
        pinned=reuse_r27.verify_files(ROOT/"target/release",PAYLOAD)
        write(ROOT/"target/r27-build.json",dict(revision=revision,metal=still_build.inspect(),binary=pinned))
        return
    assets=check_assets(opt.assets)
    if opt.action in ("register","references","import-references","phone-check"):
        check(opt.freeze==revision,"use the full current freeze for reference operations")
        machine=machine_info(opt.blender)
        if opt.action=="register":
            host_checks.register(REGISTRATION,revision,machine,opt.blender,opt.queue_root,opt.role)
            print("REGISTERED",opt.role,host_checks.heading(machine),REGISTRATION)
            return
        role="references" if opt.action=="references" else "timing"
        opt.registration=host_checks.require(REGISTRATION,revision,machine,opt.blender,role)
        if opt.action=="references":
            return references.generate(opt,plan,revision,machine)
        if opt.action=="import-references":
            return portable_refs.import_entries(opt,plan,machine)
        # This script-only release has an existing R27 witness. A changed host or a
        # mistyped cache path must not trigger an unintended GPU regeneration.
        prior=dict(opt.registration,revision=reuse_r27.R27)
        proof=opt.reference_cache/".phone-check"/checksum([reuse_r27.R27,prior])/"phone-check.json"
        check(proof.is_file(),"missing original R27 Phone check for this registration, stop without rendering")
        return portable_refs.phone_check(opt,plan,revision,opt.registration)
    binaries=build_info()
    if opt.action=="verify":
        print("Verified sources, 14 development inputs and binaries",revision,host_checks.heading(machine_info(opt.blender)))
        return
    check(opt.freeze==revision,"use the same full freeze from the first ticket")
    opt.output.mkdir(parents=True,exist_ok=True)
    with (opt.output/".owner").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(opt,plan,revision,assets,binaries)


if __name__=="__main__":
    # Give the foreground worker a chance to terminate its own child group and
    # release its own FIFO entry. A hard kill is recovered on the next launch.
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,signal.default_int_handler)
    main()
