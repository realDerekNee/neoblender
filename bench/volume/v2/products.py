"""Full-HD edition. Keep the original phone and the speaker's machined geometry."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shots import shot as first_edition


def shot(name, t):
    src = first_edition(name, t)
    if name == "phone":
        return src
    lines = src.splitlines()
    parts = [x for x in lines if x.startswith("piece_")]
    out = []

    def panel(p, aim, size, power, color):
        out.append(
            f'light_area("p{len(out)}",pos={p},target={aim},size={size},energy={power},color=#{color})'
        )

    def beam(p, aim, cone, fall, power, color):
        out.append(
            f'light_spot("s{len(out)}",pos={p},target={aim},spot={cone},blend={fall},energy={power},color=#{color})'
        )

    def cam(p, aim, lens):
        out.append(f'cam("hero",pos={p},target={aim},lens={lens})')

    e = t * t * (3 - 2 * t)
    if name == "stage":
        out.append(
            f'env("dark_studio",strength=0,fog=1.28,fog_size=(8,5.2,4.8),fog_center=(0,0.47,1.73),smoke_style="plumes",smoke_scale=1.72,smoke_phase={0.28+1.35*t},smoke_steps=24,fog_color=#f4f7ff,fog_anisotropy=0.51)'
        )
        out += parts
        reveal = 0.012 + 0.988 * min(e * 1.55, 1)
        beam((-2.94, 1.78, 3.7), (-1.74 + 1.94 * e, -1.45, 0.1), 12, 0.41, 4850, "ffc083")
        beam((3.08, 2.12, 3.85), (1.74 - 2.36 * e, -1.02, 0.05), 13, 0.37, 5200, "83caff")
        beam((0.6, 2.42, 3.48), (-1.6 + 2.28 * e, 0.28, 0.24), 17, 0.76, 1450, "c6d7ff")
        panel((-2.69, 1.05, 1.37), (0, 0, 1), (0.21, 2.2), 39, "ff9253")
        panel((2.68, 0.77, 1.56), (0, 0, 1), (0.19, 2.47), 36, "699fff")
        panel((-1.8 + e, -3.48, 3.64), (0, 0, 1.2), (1.17, 2.23), 155 * reveal, "fff2dc")
        beam((-2.97, -0.13, 0.78), (0.32, -1.37, 0.23 + 0.37 * e), 16, 0.87, 690, "ffbb7e")
        beam((3.2, -0.13, 1.12), (-0.55, -1.23, 0.43), 15, 0.93, 690, "8cbbff")
        cam((2.93 - 1.79 * e, -7.34 + 0.46 * e, 1.62 - 0.68 * e), (0, 0, 1.16), 52)
    elif name == "perfume":
        key = (0.88, 0.415, 1.15 - 0.38 * e)
        out.append(
            'env("dark_studio",strength=0,fog=0.024,fog_size=(9,5.2,5.4),fog_center=(0,0.35,2.6),fog_color=#f7ecdf,fog_anisotropy=0.32,volume_bounces=2,liquid_size=(1.255,0.648,1.10),liquid_center=(0,0,0.723),shell_size=(1.434,0.824,1.594),shell_center=(0,0,0.796),liquid_scatter=(0.63,0.48,0.37),liquid_absorb=(0.89,1.84,2.91),liquid_g=0.32,liquid_ior=1.5,liquid_guide='
            + str(key)
            + ")"
        )
        for part in parts:
            k = int(part.split(" ")[0].split("_")[1])
            if k in (3, 90, 91):
                continue
            if k == 1:
                part = part.replace("#39251e", "#19141a").replace("roughness=0.22", "roughness=0.16")
            if k == 2:
                part = part.replace("#fffbf7", "#fffefd")
            if k >= 92:
                part = part.replace("-0.428,", "-0.412,").replace("color=#ffdc9c", "color=#fff3c7")
            out.append(part)
        # A rounded, transmitting inner wall gives the pour a real refracting silhouette.
        out.append(
            'stem = cyl(0.021,1.265,segs=32) | rot(0,-6,0) | move(0.07,-0.18,0.88) | mat("clear_glass",color=#fff7e9,ior=1.33,roughness=0.025,transmission=1)'
        )
        out.append(
            'chamber = box(1.29,0.68,1.142) | bevel(0.085,segs=9) | move(0,0,0.727) | mat("clear_glass",color=#fffdf8,ior=1.28,roughness=0.015,transmission=1)'
        )
        panel(key, (-0.6, -0.1, 0.34), (0.154, 0.284), 70, "fff1cc")
        panel((-3.96, 0.56, 1.76), (0, 0, 0.98), (0.124, 2.54), 63, "c5ddff")
        panel((4.2, 0.69, 1.24), (0, 0, 1.11), (0.14, 2.16), 74, "ffd59f")
        panel((-2.3, -1.74, 1.7), (0, 0, 1.01), (0.19, 2.47), 67, "ffebcc")
        panel((2.45, -1.87, 1.47), (0, 0, 1.01), (0.14, 2.73), 65, "ffdfa7")
        panel((0, -3.51, 2.47), (0, -0.3, 0.9), (2.77, 1.16), 18, "fff5d8")
        beam((4.9, 1.44, 2.53), (-1, -0.35, 0.19 - 0.46 * e), 15, 0.72, 3400, "ffd8a0")
        beam((-4.51, 0.73, 1.13), (0.36, -1.1, 0.51 - 0.41 * e), 19, 0.89, 1170, "9bc3ff")
        panel((-1.31, -3.82, 1.23), (0, -0.27, 0.85), (0.31, 2.63), 25, "fff3ca")
        cam((-3.07 + 1.58 * e, -6.05 - 0.42 * e, 2.57 - 0.47 * e), (0, 0, 1.074), 51)
    else:
        raise ValueError(name)
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if sys.argv[1] == "hero":
        root = Path("target/vol2")
        root.mkdir(exist_ok=True, parents=True)
        for name in ("phone", "stage", "perfume"):
            p = root / f"{name}.nb"
            if p.exists() and p.read_text() != shot(name, 35 / 59):
                raise ValueError(f"{p} belongs to a different take")
            p.write_text(shot(name, 35 / 59))
    else:
        print(shot(sys.argv[1], float(sys.argv[2])), end="")
