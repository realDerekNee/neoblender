"""Directional transmission of the two renderers and independent GGX integral."""
import csv
from pathlib import Path
from PIL import Image, ImageDraw
from fuzz_figures import font


def chart(root):
    with (root/"flux.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root/"flux-summary.csv").open() as f:
        ratios = {r["model"]:float(r["ratio"]) for r in csv.DictReader(f)}
    white, text, grid = "#f4f8fe", "#c2ceda", "#344450"
    colors = dict(split="#a99bfb", shortgap="#62e1bd", T_directional="#ffb475", cycles=white)
    canvas = Image.new("RGB", (1420, 832), "#10151d")
    draw = ImageDraw.Draw(canvas)
    def label(x, y, s, n=20, c=text, bold=False, anchor="la"):
        draw.text((x, y), s, fill=c, font=font(n, bold), anchor=anchor)
    label(50, 32, "NEOBLENDER    /    ROUGH GLASS    +    CYCLES", 17, colors["shortgap"], True)
    label(50, 68, "How much light crosses the interface?", 42, white, True)
    label(50, 132, "White glass    /    IOR 1.5    /    roughness 0.94    /    32 directions on each side    /    1,024 samples per seed", 21)
    for x, key, title in [(56, "cycles", "Cycles"), (270, "split", "R1"), (436, "shortgap", "R2"),
                          (615, "T_directional", "GGX normalized per direction   T / (R + T)")]:
        if key == "cycles":
            draw.ellipse((x, 192, x+11, 203), outline=white, width=3)
        else:
            draw.line((x, 198, x+28, 198), fill=colors[key], width=4)
        label(x+42, 184, title, 21, colors[key], True)
    for x, side, title, lo in [(105,"enter","Low to high index",.85),(806,"exit","High to low index",0.)]:
        label(x, 246, title, 25, white, True)
        w, h, bottom = 550, 303, 610
        def y(t):
            return bottom-h*(t-lo)/(1.-lo)
        data = [r for r in rows if r["side"] == side]
        steps = 3 if lo else 5
        for j in range(steps+1):
            t = lo+(1.-lo)*j/steps
            draw.line((x,y(t),x+w,y(t)),fill=grid,width=1)
            label(x-16, y(t), f"{t:.0%}", 18, anchor="rm")
        for i in range(6):
            xx=x+w*i/5
            label(xx, bottom+23, f"{i/5:.1f}", 18, anchor="mm")
        label(x+w/2, bottom+57, "Incidence cosine", 20, anchor="mm")
        for name, color in colors.items():
            points = [(x+w*float(r["mu"]), y(float(r[name]))) for r in data]
            if not all(bottom-h-3 <= yy <= bottom+3 for xx, yy in points):
                raise ValueError("outside plot")
            if name == "cycles":
                for xx, yy in points:
                    draw.ellipse((xx-4,yy-4,xx+4,yy+4),outline=color,width=2)
            else:
                draw.line(points,fill=color,width=3 if name!="shortgap" else 5,joint="curve")
    draw.line((50,712,1370,712),fill=grid,width=2)
    label(50, 737, "Projected mean transmission ratio    /    entering divided by exiting", 21, text)
    label(50, 774, f"Reciprocal target   2.250        R2   {ratios['shortgap']:.3f}        Cycles   {ratios['cycles']:.3f}        Directional normalization   {ratios['T_directional']:.3f}", 23, white, True)
    canvas.save(root/"flux.png")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    chart(p.parse_args().report)
