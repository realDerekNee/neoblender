"""Create proof reels from decoded deliverables. The review encode is never scored."""

from PIL import Image, ImageDraw
import sys
from grade9 import p, frames, table, read
from ship import old, stock
from review7 import encoder
from compare import label

ink = "#11171b"
white = "#f5f7f5"
muted = "#bac6cb"
gold = "#f1bf72"
teal = "#70e0c2"
shots = {
    "pavilion": (
        "01",
        "BARCELONA PAVILION",
        "展馆外景",
        "H. Cheggour & C. Andres   ·   CC BY   ·   改编",
        "展馆入口",
        496,
        301,
    ),
    "washer": (
        "02",
        "STUDIO    /    WASHER",
        "棚拍金属",
        "Marek Moravec   ·   CC0   ·   改编",
        "金属滚筒与高光",
        496,
        391,
    ),
    "traffic": ("03", "NEON TOWN", "汽车跟拍", "leonkin   ·   CC0   ·   改编", "车身与遮挡", 446, 468),
    "flight": ("04", "RACE SPACESHIP", "开发镜头", "NeoBlender   ·   既有开发镜头", "座舱金属边", 836, 306),
}
tiers = {
    "moving": "动态区域重算",
    "matte": "静态视点缓存",
    "10,sail": "光路复用",
    "10,even128": "细边逐帧追踪",
}


def render_card(scene, index, images, version, elapsed, result, recovery=False):
    num, title, cn, by, caption, u, v = shots[scene]
    if scene == "flight":
        by = "Alessandro Chiffi   /   ONdata Studio   ·   CC BY   ·   改编"
    sheet = Image.new("RGB", (1920, 1080), ink)
    d = ImageDraw.Draw(sheet)
    label(d, (24, 37), f"NEOBLENDER   /   09     {num}   {title}", 24, white, mono=True, bold=True)
    label(
        d, (1338, 36), cn + "    ·    " + result, 22, teal if result == "通过画质验收" else gold, right=True
    )
    clock = f"24 fps     F{index:03} / 239"
    if recovery:
        clock = f"0.25x     F{index:03} / 060"
    label(d, (1896, 38), clock, 22, white, mono=True, right=True)
    d.line((24, 70, 1896, 70), "#384148", 3)
    progress = (index - 1) / 59 if recovery else index / 239
    d.line((24, 70, 24 + round(1872 * progress), 70), teal, 3)
    for col, rgb in enumerate(images):
        x = 24 + 944 * col
        frame = Image.fromarray(rgb)
        label(d, (x, 106), version[col], 25, [gold, teal][col], bold=True)
        info = f"{elapsed[col]:.2f} s"
        if col:
            info += f"     {elapsed[0] / elapsed[1]:.2f}x"
        label(d, (x + 928, 106), info, 23, white, right=True, mono=True)
        sheet.paste(frame.resize((928, 522), Image.Resampling.LANCZOS), (x, 139))
        label(d, (x, 694), caption + "    /    原尺寸", 21, muted)
        label(d, (x + 928, 694), f"x {u:04}    y {v:04}    928 x 308", 18, muted, right=True, mono=True)
        sheet.paste(frame.crop((u, v, u + 928, v + 308)), (x, 722))
    label(d, (24, 1054), by, 18, muted)
    label(
        d, (1896, 1054), "左侧按成功用时    ·    右侧含重试    ·    统计取自原始成片", 18, muted, right=True
    )
    return sheet


def export(tag):
    recovery = tag == "queue1b"
    shot = tag if tag in shots else "flight"
    if shot == "flight":
        source = old
        elapsed = [stock["success"], read(tag + "-video.json")["wall"]]
        version = ["原版   /   64 spp", "光路复用   /   " + tag]
        ok = all(x["passed"] == "True" for x in table(p / (tag + "-quality.csv")))
    else:
        source = p / (shot + "-64.mp4")
        (row,) = table(p / (shot + "-result.csv"))
        elapsed = [float(row["base"]), float(row["wall"])]
        version = ["原版   /   64 spp", tiers[row["tier"]] + "   /   自动选档"]
        ok = row["accepted"] == "True"
    status = "通过画质验收" if ok else "画质未通过"
    if shot == "pavilion":
        status = "开头被遮挡，仅作诊断"
    stem = tag if tag == "burst4" else shot
    path = p / (stem + "-comparison.mp4")
    if recovery:
        data = read("queue1b-video.json")
        assert [x["first"] for x in data["attempts"]] == [0, 31]
        version[1] = "同配置复测    /    F031 续渲"
        path = p / "flight-recovery.mp4"
    with encoder(path) as ff:
        for i, images in enumerate(zip(frames(source), frames(p / (tag + ".mp4")), strict=True)):
            if recovery:
                if not 1 <= i <= 60:
                    continue
                status = "中断前" if i < 31 else ("恢复首帧" if i == 31 else "恢复后")
                status += "    /    四分之一速"
            card = render_card(shot, i, images, version, elapsed, status, recovery)
            if recovery:
                ff.stdin.write(card.tobytes() * 4)
                if i == 31:
                    card.save(p / "flight-recovery-F031.png")
                continue
            ff.stdin.write(card.tobytes())
            if i in ((16, 201) if shot == "flight" else (103, 229)):
                card.save(p / f"{stem}-F{i:03}.png")
    assert ff.returncode == 0 and i == 239
    print(path.name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        export(tag)
