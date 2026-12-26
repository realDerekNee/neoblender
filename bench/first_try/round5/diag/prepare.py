"""Rebuild the reviewed R4 T diagnostics in this directory. No scene execution."""
import csv
import io
import re
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
RIVER = HERE.parents[1] / ".nb-r4" / "river"
GROUPS = (("hare", "gold"), ("ink", "jade"), ("lime", "kelp"))
GLOSS, MATTE = b"glossy_ceramic", b"matte_plastic"
PRESET = re.compile(rb'\| mat(?:erial)?\("([^"]+)"')

# Manually reviewed one-based lines. Both sets use the exact R4 /1/scene.nb.
# New lines, old lines, what the lines depict, and boundaries of the edit.
REVIEW = {
    1: ([2, 3, 149, 277], [2, 93, 367], "水面大板、岸台地基及平地、鱼市后墙",
        "保留驳岸石块、石阶、突出墙段、棚顶与门。旧版椭球含水纹、苔藓及鱼。"),
    2: ([2, 3], [1, 2], "棚拍地面、后墙", "升降台底座、托板、轴销、连杆及滑槽均保留。"),
    3: ([2, 3], [1], "新版棚拍地面及后墙，旧版仅后墙", "保留前叉、整轮、钢索及刹车组件。"),
    4: (range(2, 56), [1, 2, 3], "整片馆内地板及两面墙",
        "新版前 52 块是连续木地板，旧版为单块胡桃木板。保留楼梯、球桌、护栏、吧台和球杆架。"),
    5: ([2, 3], [1, 2], "棚拍地面、后墙", "保留公仔的彩陶及圆座、金边、碗和所有配件。"),
    6: ([2, 3], [1, 2], "棚拍地面、后墙", "保留玩具底座、固定轴、翘板、球和铃。"),
    7: ([2, 3, 40, 41], [2, 3], "上下两级田地大板",
        "保留弯道、挡土墙、包装房和树木等。远山为椭球造型，排除两版远山。"),
    8: ([5], [5], "白色发光地板", "保留机座、辊、曲柄、面片和白底发光参数。"),
    9: ([3, 4, 5, 6, 182], [4, 5, 6, 7, 8], "外围大底板、顶板、两侧及后墙",
        "新版 182 是出口后墙，183 是灯牌。保留灯牌、防滑弯道、水纹、玻璃、钢肋及生物。"),
    10: ([4], [5], "木桌面", "保留木纹参数、壶、锥头、浅盘及橙子。"),
    11: ([6, 7, 8, 9, 52], [5, *range(19, 31), 123], "碗池外围地坪、前方平路与后方街道路面",
         "保留双碗、池沿、看台台阶、划线、建筑及道具。旧版 o4 是环绕碗池的混凝土地坪。"),
    12: ([5], [5], "沙地大板", "保留独立沙粒、蟹、壳及动作。"),
    13: ([5], [6], "蓝灰雾背景墙", "石头是灯的承托道具，保留黑石、灯及火焰。"),
    14: ([3, *range(65, 69), *range(149, 153)], [4, 146, 147, 148, 149, 160, 231, 255, 279],
         "更衣区地面、湿区四块地板、三墙和顶板",
         "保留柜子、门槛、砖缝、窗、池底、水、踏步、隔板和洁具。旧版瓷砖墙及地面共 7 行。"),
    15: ([1], [1], "桌面", "新版光瓷仅用于鼻子、眼和三枚针头。"),
    16: ([1], [2], "边界案例：指定深蓝玻璃板",
         "题面指定玻璃及蓝边。15×15 的 glass0 也充当底板，按指定实物保留。冰片和冰枝均不动。"),
    17: ([1, *range(2, 33, 3)], [1, 79], "温室地板及远端背板", "保留门、网格栈道、铁架、楼梯及植物。"),
    18: ([1], [1], "白色地面", "新版光瓷仅用于胶带卷、拉出段及垂片，保留切割座。"),
    19: ([2, 3, 48, 49], [1, 2, 39, 41], "沙地、平台及挡沙墙", "木道、洗脚池、更衣亭及旅馆保留。"),
    20: ([1], [2], "浅木桌面", "保留布、金属齿、止扣、拉头及动画。"),
}


def digest(data):
    return sha256(data).hexdigest()


def build():
    pinned = {name: h for h, name in (s.split() for s in (HERE / "sources.sha256").read_text().splitlines())}
    files = {}
    table = io.StringIO()
    audit = csv.writer(table, delimiter="\t", lineterminator="\n")
    audit.writerow(["task", "version", "group", "source_relative_to_river", "source_sha256",
                    "all_glossy_lines", "background_glossy_lines", "reviewed_line1:object=preset",
                    "replaced_count", "replaced_line1", "replaced_object", "result_sha256",
                    "diagnostic_file", "reviewed_surfaces", "scope_note"])
    for n in range(1, 21):
        task = f"T{n:02d}"
        new, old, role, note = REVIEW[n]
        pair = GROUPS[(n - 1) // 7]
        for version, group, selected in zip(("new", "old"), pair, (new, old)):
            path = f"{group}/{task}/1/scene.nb"
            input_file = HERE.parent / "T" / "river" / task / f"{version}.nb"
            src = (input_file if input_file.exists() else RIVER / path).read_bytes()
            if pinned[path] != digest(src):
                raise ValueError(f"Source changed, review again: {path}")
            lines = src.splitlines(keepends=True)
            reviewed, hits, changed = [], [], {}
            for i in selected:
                line = lines[i - 1]
                name = line.split(b" = ", 1)[0].decode("ascii")
                preset, = PRESET.findall(line)
                reviewed.append(f"{i}:{name}={preset.decode('ascii')}")
                if preset != GLOSS or n == 16:
                    continue
                hits.append(i)
                if version == "new":
                    if (line.count(GLOSS) != 1 or b' = box(' not in line or b' | tag(' in line
                            or b' | parent(' in line or b' | mat("glossy_ceramic",' not in line):
                        raise ValueError(f"Unexpected background: {path}:{i}")
                    lines[i - 1] = line.replace(GLOSS, MATTE, 1)
                    changed[i] = name
            result = b"".join(lines)
            output = f"{task}.nb" if changed else ""
            if output:
                files[output] = result
            audit.writerow([task, version, group, path, digest(src), src.count(GLOSS), len(hits),
                            ",".join(reviewed), len(changed), ",".join(map(str, changed)),
                            ",".join(changed.values()), digest(result), output, role, note])
    files["audit.tsv"] = table.getvalue().encode("utf-8")
    return files


if __name__ == "__main__":
    results = build()
    for name, data in results.items():
        path = HERE / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite a different file: {path}")
    for name, data in results.items():
        path = HERE / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
    print("Verified", ", ".join(results))
