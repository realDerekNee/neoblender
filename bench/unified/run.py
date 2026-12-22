#!/usr/bin/env python3
"""Studio-only R27 runner. plan, verify and summary never render."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

from plan import (HERE, INTEGRATED, ROOT, VERSION, FRESH, check, checksum,
                  data, digest, read, samples, sequence, write, clean_env,
                  quality_frames, film_transport, FILM_SAMPLES, FILM_NOTE)
import audit
import still_build
import oidn_commands
import cycles_policy
import references
import reference_cache
from engine import Frame
from leases import LOCK, Queue, StopDevice, budget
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
    bins={key:digest(ROOT/"target/release"/key) for key in PAYLOAD}
    check(data(ROOT/"target/r27-build.json")==dict(binary=bins,revision=source_tree(),metal=still_build.inspect()),
          "different build, toolchain or Apple Silicon host")
    return bins


def studio_info(exe):
    check(sys.platform=="darwin" and platform.machine()=="arm64","native macOS ARM required")
    def call(*args):
        return subprocess.check_output(args,text=True,env=clean_env(),timeout=30)
    info,=json.loads(call("/usr/sbin/system_profiler","SPHardwareDataType","-json"))["SPHardwareDataType"]
    check(info["machine_name"]=="Mac Studio","release locked to Mac Studio")
    check(int(call("/usr/sbin/sysctl","-n","hw.memsize"))>=64*GIB,"need 64 GiB")
    sdk=call(str(exe),"--version")
    check(re.search(r"^Blender 5\.3\.0(?:\s|$)",sdk) and re.search(r"build hash:\s*"+VERSION+r"\b",sdk),
          "Blender must be 5.3.0 "+VERSION)
    uid=info.get("platform_UUID") or info.get("serial_number")
    check(uid and (LOCK.parent/".gpu-queue").is_dir(),"missing Studio identity or queue")
    oidn=exe.resolve().parents[1]/"Resources/lib/libOpenImageDenoise.dylib"
    check(oidn.is_file(),"missing bundled OIDN")
    os.environ["UNIFIED_OIDN_FILE"]=str(oidn)
    return dict(model=info["machine_name"],chip=info["chip_type"],machine=checksum(uid),
                os=platform.mac_ver()[0],version=VERSION,blender=digest(exe),oidn=digest(oidn))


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
    doc=dict(revision=run["revision"],cycles_protocol=cycles_policy.POLICY,scenes=rows,physical=physical,all_won=all((r["ratio"] or 0)>=1 for r in rows),
             film_scope=FILM_NOTE,groups={})
    for name,group in [("internal10",internal),("development14",dev),("sealed4",rows[14:])]:
        ok=[r for r in group if r["ratio"] is not None]
        metrics=dict(qualified=len(ok),size=len(group),at_least_parity=sum(r["ratio"]>=1 for r in ok))
        if len(ok)==len(group):
            worst=min(group,key=lambda x:x["ratio"])
            metrics.update(geomean=math.exp(sum(math.log(x["ratio"]) for x in group)/len(group)),
                           worst=worst["scene"],minimum=worst["ratio"])
        doc["groups"][name]=metrics
    write(output/"SCORES.json",doc)
    lines=["# Mac Studio · "+run["revision"],"",
           "Metal 物理检查"+("通过" if physical else "未通过或缺测")+"。","",
           "旧版固定样本原色方便与前几轮直接比较。改用双方降噪后成片，避免把滤波差异当成噪声或锐度优势，并计入 Cycles 正常自适应的节时。","",
           "R27 保持默认自适应及 Accurate 双辅助图降噪计时。两路原色参考合计从上限四倍、至少 512 样本起步，独立累加至整图显示域 PSNR 严格高于 40 dB。","",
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
    (output/"SCORES.md").write_text("\n".join(lines)+"\n")
    print(json.dumps(doc["groups"]),flush=True)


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
        with tempfile.TemporaryDirectory(dir=output/".scratch") as tmp:
            ctx=Frame(job,f,out,Path(tmp),queue,exe,assets)
            cache=run.get("reference_cache") if "size_bytes" not in job else None
            if f in sampled:
                ctx.reference(boxes,run.get("studio"),Path(cache) if cache else None)
                boxes=ctx.boxes
                if not f:
                    anchor=ctx.identity
            else:
                ctx.bind_transport(film_transport(anchor,f))
            for seed in job["seeds"]:
                previous[seed]=measure(ctx,seed,previous.get(seed))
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
    check(options.action=="suite" or (out/"run.json").is_file(),"missing development run")
    # The upstream instance receipt checker reads this option in the parent.
    # Bind it to the same policy as its sanitized child environment.
    os.environ["NB_INSTANCED_DETAIL"]="0"
    machine=studio_info(options.blender)
    binding=dict(film_quality_frames=list(FILM_SAMPLES),
                 disk_gib=dict(start=options.start_free_gib,ticket=options.ticket_free_gib),
                 reference_cache=str(options.reference_cache),revision=revision,freeze=options.freeze,suite=checksum(plan),assets=assets,binaries=binaries,
                 studio=machine,flags=FRESH,cycles_protocol=cycles_policy.POLICY,camera=dict(
                     policy="cycles_half_v1", cap="timed", step=16))
    if (out/"run.json").exists():
        run=data(out/"run.json")
        check({k:run[k] for k in binding}==binding,"mixed hosts, frozen identity, sources or binaries")
    else:
        check(not any(x.name!=".owner" for x in out.iterdir()),"output directory not empty")
        check(shutil.disk_usage(out).free>=options.start_free_gib*GIB,
              f"Studio requires {options.start_free_gib} GiB free before the first ticket")
        run=dict(binding,started=time.time())
        write(out/"run.json",run)
    check(not (out/"STOP.json").exists(),"device stop recorded, inspect tickets")
    jobs,assets_dir=select_stage(options,plan,run)
    if options.action=="suite":
        jobs=ready_jobs(options,plan,machine,checksum(run))
    queue=Queue(out,minimum=options.ticket_free_gib*GIB)
    queue.check_space()
    (out/".scratch").mkdir(exist_ok=True)
    if not (out/"physical.json").exists():
        check(not list((out/"tickets").glob("audit-*")), "incomplete Metal probes, no automatic retry")
        try:
            audit.run(ROOT/"target/release/examples/physics_audit",out,checksum(run),queue)
        except Exception as e:
            write(out/"STOP.json",dict(reason=str(e),at=time.time()))
            publish(out,plan,run)
            raise
    if (out/"pending").is_dir():
        publish(out,plan,run)
    for job in jobs:
        base=out/job["id"]
        if base.exists():
            check((base/"done.json").exists() or (base/"failure.json").exists(),
                  "partial prior job, no automatic retry")
            continue
        pending_path(out,job).unlink(missing_ok=True)
        base.mkdir()
        try:
            run_job(job,assets_dir,out,queue,run,options.blender)
        except Exception as exc:
            write(base/"failure.json",dict(error=str(exc) or type(exc).__name__,type=type(exc).__name__,
                                           run=checksum(run),job=checksum(job)))
            print(job["id"],"unscored",exc,flush=True)
            if isinstance(exc,StopDevice):
                write(out/"STOP.json",dict(reason=str(exc),at=time.time()))
                raise
        finally:
            publish(out,plan,run)


def arguments(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["plan","verify","suite","holdout","summary","stamp","references"])
    parser.add_argument("--assets",type=Path,default=ROOT/"inputs")
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    parser.add_argument("--blender",type=Path,default=EXE)
    parser.add_argument("--freeze",help="Full predeclared code commit, required from the first ticket for holdout eligibility")
    parser.add_argument("--holdouts",type=Path)
    parser.add_argument("--start-free-gib", type=int, default=20, help="initial free space in GiB (20)")
    parser.add_argument("--ticket-free-gib", type=int, default=10, help="per-ticket free space in GiB (10)")
    parser.add_argument("--reference-cache",type=Path,default=reference_cache.DEFAULT)
    parser.add_argument("--stills-only",action="store_true",help="publish or time the 13 stills independently")
    parser.add_argument("--only",nargs="+",help="optional development IDs for reference generation")
    parser.add_argument("--max-rounds",type=int,help="explicit pause after this many balanced rounds, no score on pause")
    opt=parser.parse_args(argv)
    if opt.stills_only and (opt.only or opt.action not in ("references","suite")):
        parser.error("--stills-only applies to references or suite, without --only")
    if (opt.only or opt.max_rounds is not None) and opt.action!="references":
        parser.error("--only and --max-rounds apply to references only")
    if opt.max_rounds is not None and opt.max_rounds<1:
        parser.error("--max-rounds must be positive")
    if not (1 <= opt.ticket_free_gib <= opt.start_free_gib):
        parser.error("require 1 <= --ticket-free-gib <= --start-free-gib")
    return opt


def main():
    opt=arguments()
    for key in ("assets","output","blender","holdouts","reference_cache"):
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
        publish(opt.output,plan,run)
        return
    revision=source_tree()
    if opt.action=="stamp":
        write(ROOT/"target/r27-build.json",dict(revision=revision,metal=still_build.inspect(),
              binary={k:digest(ROOT/"target/release"/k) for k in PAYLOAD}))
        return
    assets=check_assets(opt.assets)
    if opt.action=="references":
        return references.generate(opt,plan,revision,studio_info(opt.blender))
    binaries=build_info()
    if opt.action=="verify":
        print("Verified sources, 14 development inputs and binaries",revision)
        return
    opt.output.mkdir(parents=True,exist_ok=True)
    with (opt.output/".owner").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(opt,plan,revision,assets,binaries)


if __name__=="__main__":
    main()
