"""质检用缩略图。每景一张，按 G/N/V/L/A 分栏，每行一个位置组。"""
import csv
from pathlib import Path
from statistics import median
import sys
from PIL import Image, ImageDraw, ImageOps

root = Path(sys.argv[1])
with (root/"metadata.csv").open(encoding="utf-8-sig", newline="") as f:
    data = list(csv.DictReader(f))
out = root/"qc"
out.mkdir(exist_ok=True)
for scene in sorted({r["scene"] for r in data}):
    rows = [r for r in data if r["scene"] == scene]
    count = max(int(r["group"]) for r in rows)
    cols = [max(int(r["slot"]) for r in rows if r["condition"] == c) for c in "GNVLA"]
    canvas = Image.new("RGB", (sum(cols)*130+10, count*124+43), "#112c3f")
    d = ImageDraw.Draw(canvas)
    for i,c in enumerate("GNVLA"):
        offset = 5+sum(cols[:i])*130
        d.rectangle((offset,6,offset+cols[i]*130-5,31),fill=("#137a73","#315b85")[i%2])
        d.text((offset+6,10), f"{scene}    {c}", fill="white", font_size=15)
        for r in [v for v in rows if v["condition"] == c]:
            x, y = offset+130*(int(r["slot"])-1), 39+124*(int(r["group"])-1)
            with Image.open(root/r["path"]) as im:
                im.draft("RGB", (125,95))
                thumb = ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"),(125,95))
                canvas.paste(thumb,(x,y))
            label = r["id"]
            if c == "A" and r.get("occlusion_side"):
                level = "A1" if r["variant"] == "occlusion_light" else "A2"
                label += f"  {level}-{r['occlusion_side'][0].upper()}"
            d.text((x,y+96), label, fill="white", font_size=12)
    canvas.save(out/f"{scene}.jpg",quality=90)
    lookup = {(r["condition"],r["group"],r["slot"]):int(r["gray_mean"]) for r in rows}
    ratios = [int(r["gray_mean"])/max(1,lookup["N",r["group"],r["slot"]]) for r in rows if r["condition"]=="L"]
    value = median(ratios)
    print(f"{scene} 暗光/对应正常图灰度中位比 {value:.2f}" + ("，请检查曝光与暗部细节。" if not .35 <= value <= .80 else ""))
print(f"请查看 {out} 的分组缩略图，核对批次与站位。")
