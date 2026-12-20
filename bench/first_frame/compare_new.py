"""Score a 3x paired first-open or press-render trial from saved outputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from gate import evaluate
from pack import valid_bundle_hits
from verify import difference, pixels


def load(path):
    return json.loads(path.read_text())


def check_hosts(row, engine, barrier, *, height=360):
    stamp = row["request_ns"]
    hosts = row["hosts"]
    if (row["engine"] != engine or not row["blender_pool"] or row["host_start"]
            or row["cache_hit"] or row["scene_resident"] or row["archive"]
            or row.get("variant") or row.get("resident") or row["barrier"] != barrier
            or row["seeds"] != [42] or row["edits"] or row["runs"] != 1
            or height not in (180, 360) or row["height"] != height):
        raise ValueError("unexpected scene reuse or render settings")
    split = bool(row.get("split_collection"))
    if split and (engine != "neo" or row.get("name") != "monster" or not row.get("material_workers")
                  or not row.get("overlap_geometry")):
        raise ValueError("unexpected mesh worker configuration")
    adjunct = int(row.get("subdivision_host", 0))
    if adjunct and (adjunct not in (1, 2) or engine != "neo" or split or row.get("name") != "classroom" or not row.get("native_stream")):
        raise ValueError("unexpected subdivision worker")
    if (len(hosts) != (1 if engine == "cycles" else 1+row["chart_workers"]+int(split)+int(adjunct))
            or len({h["pid"] for h in hosts}) != len(hosts)
            or stamp < row["prepared_ns"] or not row["startup_ms"] > 0):
        raise ValueError("invalid host preparation")
    start = hosts[0]["start"]
    if source := row.get("zstd_input"):
        if (barrier or not row.get("native_source") or not row.get("image_source")
                or row.get("shared_input") or row.get("material_workers") or not 1 <= source["blocks"] <= 8192
                or not 12 <= source["bytes"] <= 512 << 20 or not 0 <= source["begin_ms"] < source["ready_ms"]
                <= (min(h["opening"] for h in hosts)-stamp)/1e6):
            raise ValueError("Zstandard preparation must be inside the same first-open interval")
    concurrent = row.get("parallel_open", False)
    if row.get("scene_only") and (not split or barrier or not row.get("shared_input")
                                  or not row.get("static_mesh") or concurrent):
        raise ValueError("appended scenes require a new self-contained input")
    if concurrent and (not split or barrier or not row.get("shared_input") or not row.get("stream_mesh")):
        raise ValueError("parallel opening requires a new split file request")
    if row.get("shared_input"):
        source = row["shared_input"]
        readers = hosts[1:] if concurrent else hosts
        if (engine != "neo" or not row.get("material_workers")
                or not 0 <= source["begin_ms"] < source["begin_ms"] + source["inflate_ms"]
                <= source["ready_ms"] <= (min(h["opening"] for h in readers) - stamp)/1e6):
            raise ValueError("source must be expanded inside the same file request")
        if "blocks" in source:
            work = source["inflate_ms"] + source["write_ms"] - source["overlap_ms"]
            if (source["blocks"] < 1 or not 0 <= source["overlap_ms"] <= min(
                    source["write_ms"], source["inflate_ms"])
                    or not work <= source["ready_ms"] - source["begin_ms"] + .001):
                raise ValueError("invalid decompression and write intervals")
    for index, host in enumerate(hosts):
        mesh_reader = split and index == len(hosts)-1
        partial = bool(index and row.get("material_workers") and not mesh_reader)
        staged = barrier and not (partial or mesh_reader)
        if (host["sequence"] != 1 or host["staged"] != staged or host["start"] != start
                or (host.get("mesh_count", 0) > 0) != mesh_reader
                or (host.get("material_count", 0) > 0) != partial
                or not stamp <= host["opening"] <= host["opened"]
                or (host["opened"] > start if staged else host["opening"] < start)
                or (not barrier and start != stamp)):
            raise ValueError("expected one independent first request per host")
    total = row["file_to_png_ms"]
    render = row["first_command_ms"] if barrier else total
    if (not 0 < render <= total < math.inf
            or abs(total-render-(start-stamp)/1e6) > 0.001):
        raise ValueError("incorrect timing origin")
    if engine == "cycles":
        if row["spp"] != 4 or not row["denoise"] or row["button_ns"] < start or row["pipeline_pack"]:
            raise ValueError("unexpected Cycles budget or timer")
        if (abs(render-(row["saved_ns"]-start)/1e6) > 0.001
                or abs(row["button_to_png_ms"]-(row["saved_ns"]-row["button_ns"])/1e6) > 0.001):
            raise ValueError("Cycles first render not measured through PNG")
    else:
        stages = row["first_stages"]
        startup = row.get("install_on_start", False)
        if startup:
            launch_ns = row["device_launch_ns"]
            load_ms = stages["t_pack_loaded"]
            if (row["device_pid"] in {h["pid"] for h in hosts}
                    or abs((row["prepared_ns"]-launch_ns)/1e6-row["startup_ms"]) > .001
                    or not 0 < load_ms <= (start-launch_ns)/1e6 + stages["t_geometry"]):
                raise ValueError("inconsistent device initialization clock")
        if (not row["pipeline_pack"] or not row["direct"] or not row["still_only"] or not row["refinement"]
                or not valid_bundle_hits(stages, startup, row.get("extended_pack") is True)
                or not row["stream_charts"]
                or abs(render-row["launch_to_png_ms"]) > 0.001
                or not total < row["refinement"]["file_to_full_ms"]):
            raise ValueError("need verified pack, streamed charts and an actual refinement")
    return render


def check_geometry(row, capture, elapsed):
    stages = row["first_stages"]
    if row.get("subdivision_host"):
        aux = capture["subdivision"]
        main = capture["stages"]
        if (not 0 < aux["subdivision_meshes"] == main["subdivision_meshes"] <= main["subdivision_draws"]
                or not 0 < aux["ready_ms"] <= elapsed or not 0 < aux["subdivision_bytes"] <= 512 << 20
                or main["bulk_triangles"] != capture["triangles"]):
            raise ValueError("missing or incompatible subdivision handoff")
    if row.get("native_stream") and stages.get("prefix_triangles", 0) != capture["stages"].get("prefix_triangles", 0):
        raise ValueError("incomplete native prefix")
    if row.get("split_collection"):
        aux = capture["collection"]
        local = capture["stages"].get("static_triangles", 0)
        if row.get("static_mesh") and not (
                local > 0 and capture["stages"]["static_objects"] > 0
                and 0 < capture["stages"]["static_ready_ms"] <= capture["geometry_ready_ms"]):
            raise ValueError("missing static mesh handoff")
        if (aux["bulk_instances"] != row["hosts"][-1]["mesh_count"]
                or aux["bulk_triangles"] + local + capture["stages"]["bulk_triangles"] != capture["triangles"]
                or not 0 < aux["ready_ms"] <= capture["geometry_ready_ms"]):
            raise ValueError("missing or late auxiliary geometry")
    if row.get("stream_mesh") and not (
            row.get("overlap_geometry") and 0 < stages["t_positions"] <= stages["t_as_started"]
            <= stages["t_corners"] and stages["t_positions"] <= stages["t_geometry"]
            and capture["stages"]["position_tasks"] and capture["stages"]["corner_tasks"]):
        raise ValueError("missing position handoff")
    if row.get("overlap_geometry") and not (
            row.get("bulk_mesh") and row.get("early_bvh") and stages.get("prepack_hit") == 1
            and capture["geometry_ready_ms"] <= stages["t_geometry"] <= stages["t_corners"]
            <= stages["t_submitted"] <= stages["t_wait"] <= stages["t_atlas"]
            <= stages["t_render"] < elapsed):
        raise ValueError("geometry was not staged before the atlas barrier")
    if row.get("early_bvh") and stages.get("early_hit") != 1:
        raise ValueError("expected a verified opaque acceleration structure")


def check_settings(scene, baseline):
    selection = baseline.get("use_light_tree")
    if not isinstance(selection, bool) or scene.get("cycles", {}).get("use_light_tree") is not selection:
        raise ValueError("light tree setting differs from the Cycles render")
    limits = baseline.get("limits", {})
    required = {"bounces", "transparent_bounces", "volume_bounces", "caustics", "clamp", "blur",
                "width", "source_filter"}
    if (not required <= limits.keys() or baseline.get("bounces") != scene["bounces"]
            or any(scene["limits"].get(k) != limits[k] for k in required)):
        raise ValueError("scene path settings differ from the Cycles render")


def verify_grid_schedule(row):
    for pass_name in ("first_stages", "refinement_stages"):
        timing = row[pass_name]
        concurrent = timing.get("concurrent_grids")
        if row.get("parallel_bands"):
            shape = [int(v) for v in row["parallel_bands"].split("x")]
            if (row["name"] != "classroom" or row["height"] != 360 or not row.get("fine_bands")
                    or not row["group_bands"] or concurrent != 1 or timing["grids_per_command"] != 8
                    or shape != [timing["group_width"], timing["group_height"]]
                    or timing["command_count"] != 2*row["spp"]):
                raise ValueError("unexpected parallel row schedule")
        elif concurrent:
            raise ValueError("unexpected concurrent dispatch")


def compare(neo, cycles, barrier, *, height=360):
    if len(neo) != 3 or len(cycles) != 3:
        raise ValueError("need three opens from each renderer")
    stamps = set()
    settings = None
    reference = {}
    result = dict(barrier=barrier, neo=[], cycles=[], quality=[])
    for engine, group in [("cycles", cycles), ("neo", neo)]:
        tag = "cycles" if engine == "cycles" else "first"
        for index, folder in enumerate(group):
            row = load(folder / (tag+".json"))
            elapsed = check_hosts(row, engine, barrier, height=height)
            if row["request_ns"] in stamps:
                raise ValueError("repeated measurement")
            stamps.add(row["request_ns"])
            for image in ([tag] if engine == "cycles" else [tag, "first-full"]):
                file = folder / (image+".png")
                if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"][file.name]:
                    raise ValueError("unexpected PNG digest")
                data = pixels(file)
                if data.shape[:2] != (height, row["width"]):
                    raise ValueError("image size does not match the requested tier")
                if engine == "neo":
                    if image in reference and difference(reference[image], data)[0]:
                        raise ValueError("nonrepeatable pixels across fresh opens")
                    reference[image] = data
            if engine == "neo":
                capture = load(folder / "first-capture.json")
                if capture["launch_ns"] != row["hosts"][0]["start"] or not capture["triangles"]:
                    raise ValueError("missing fresh geometry")
                config = [row[k] for k in ("name","spp","mip_size","chart_workers","bulk_mesh",
                          "render_graph_only","shared_upload","short_pacing","denoiser")]
                config += [row["sha256"][x] for x in ("geometry.bin","overlay.bin")]
                config += [row.get("world_worker", 0), row["bake_threads"], row.get("early_bvh", False)]
                config += [row.get(k) for k in ("keep_charts", "stack_preview", "background_refine", "parallel_bands",
                                                       "isolate_subdivision", "install_on_start")]
                verify_grid_schedule(row)
                config += [row.get(k, False) for k in ("fine_bands", "material_workers", "camera_only_bakes", "stage_attributes", "extended_pack", "native_source")]
                config += [row.get(k, False) for k in
                           ("overlap_geometry", "stream_mesh", "static_mesh", "bounded_bands", "residual", "defer_full")]
                config.extend([bool(row.get(k)) for k in ("shared_input", "parallel_open", "group_bands", "native_stream",
                                                           "scene_only", "worker_plan")])
                config.append("blocks" in row.get("shared_input", {}))
                config.append(row.get("split_collection"))
                config.append(row.get("preview_pages"))
                config.append(row.get("subdivision_host"))
                config.append(row.get("page_route"))
                if row.get("page_route"):
                    route = row["page_route"]
                    for group in [capture, capture["refinement"]]:
                        actual = {p["page"]: p["worker"] for p in group["page_times"]}
                        if actual != dict(enumerate(route)):
                            raise ValueError("unexpected page routing")
                if row.get("preview_pages"):
                    widths = row["preview_pages"]
                    actual = {p["page"]: p["size"] for p in capture["page_times"]}
                    if (actual != dict(enumerate(widths))
                            or any(p["size"] != 384 for p in capture["refinement"]["page_times"])):
                        raise ValueError("preview or refinement texture dimensions changed")
                check_geometry(row, capture, elapsed)
                if row.get("stream_mesh"):
                    check_settings(load(folder/"scene.json"), load(cycles[index]/"cycles.json"))
                    if bool(row.get("residual")) != bool(row["first_stages"].get("residual_filter")):
                        raise ValueError("preview residual pass differs from the request")
                    if bool(row.get("residual")) != bool(row["refinement_stages"].get("residual_filter")):
                        raise ValueError("full residual pass differs from the request")
                if settings is not None and config != settings:
                    raise ValueError("mixed settings or input geometry")
                settings = config
                gate = evaluate(cycles[0], folder, ["first"], cycles[1:])
                if not all(x["qualifies"] for x in gate["measured"].values()):
                    raise ValueError("preview or refinement missed a paired quality threshold")
                result["quality"].append(gate)
            result[engine].append(elapsed)
        result[engine+"_median_ms"] = median(result[engine])
    result["height"] = height
    result["target_ms"] = 800. if settings[0] == "monster" else 500.
    result["target"] = height == 360 and result["neo_median_ms"] < result["target_ms"]
    result["under_target"] = sum(height == 360 and t < result["target_ms"] for t in result["neo"])
    result["all_under_target"] = result["under_target"] == 3
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--neo", nargs=3, type=Path, required=True)
    p.add_argument("--cycles", nargs=3, type=Path, required=True)
    p.add_argument("--barrier", action="store_true")
    p.add_argument("--height", type=int, choices=(180, 360), default=360)
    a = p.parse_args()
    print(json.dumps(compare(a.neo, a.cycles, a.barrier, height=a.height), indent=2, allow_nan=False))
