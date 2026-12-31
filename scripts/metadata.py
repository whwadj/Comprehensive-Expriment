"""把 5×100 张正式照片或 2×7 张试拍照片按采集次序编成清单。只读原片。"""
import argparse
import csv
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

PROTOCOL = json.loads((Path(__file__).resolve().parents[1] / "configs/capture.json").read_text(encoding="utf-8"))


def photo(path, root):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as im:
        if im.format != "JPEG":
            raise ValueError(f"{path} 不是 JPEG，请保留 EXIF 导出原片。")
        exif = im.getexif()
        tags = {**exif, **exif.get_ifd(34665)}
        width, height = im.size
        if tags.get(274) in (5, 6, 7, 8):
            width, height = height, width
        # JPEG 缩小解码并按 EXIF 转正。64 位差值哈希只筛查候选，不能证明泄漏与否。
        im.draft("L", (96, 96))
        gray = ImageOps.exif_transpose(im).convert("L")
        small = gray.resize((9, 8)).tobytes()
        dhash = sum((small[i] > small[i + 1]) << (i - i // 9)
                    for i in range(72) if i % 9 != 8)
        mean = gray.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))

    def tag(number):
        value = tags.get(number, "")
        if isinstance(value, bytes):
            value = value.decode("ascii", "ignore")
        return str(value).strip(" \0")

    try:
        stamp = datetime.strptime(tag(36867), "%Y:%m:%d %H:%M:%S")
        sub = tag(37521)
        stamp = stamp.replace(microsecond=int(sub[:6].ljust(6, "0")) if sub.isdigit() else 0)
        time = stamp.isoformat(timespec="microseconds")
    except ValueError:
        time = ""
    return dict(path=path.relative_to(root).as_posix(), time=time, sha256=digest,
                camera=tag(272), lens=tag(42036), focal_mm=tag(37386), eq35_mm=tag(41989),
                exposure_s=tag(33434), iso=tag(34855), width=width, height=height,
                gray_mean=mean, dhash=f"{dhash:016x}")


def natural_key(row):
    name = Path(row["path"]).name.casefold()
    return ([int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)], name)


def ordered(folder, count, args):
    paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg")]
    if len(paths) != count:
        raise ValueError(f"{folder} 需 {count} 张 JPEG，找到 {len(paths)} 张。请核对漏拍、重拍及格式。")
    rows = [photo(p, args.root) for p in paths]
    missing = [r["path"] for r in rows if not r["time"]]
    if missing:
        print(f"警告：{len(missing)} 张缺拍摄时间，例如 {missing[0]}。")
        if not args.allow_filename:
            raise ValueError("请找回带 EXIF 的原片。确认整个目录的文件名顺序可靠后才可加 --allow-filename。")
        print(f"{folder} 整个目录改按文件名自然排序。")
        rows.sort(key=natural_key)
    else:
        rows.sort(key=lambda r: (r["time"], natural_key(r)))
    for row in rows:
        row["order_source"] = "filename" if missing else "exif"
    return rows


def label(scene, condition, index, pilot):
    plan = PROTOCOL["pilot" if pilot else "main"]
    per_group = plan["per_group"]
    group, slot = divmod(index, per_group[condition])
    side = ""
    if condition == "A":
        occlusion = plan["occlusions"][slot]
        variant, side = occlusion["variant"], occlusion["side"]
    elif condition == "V":
        variant = "mild" if slot < per_group["V"] // 2 else "hard"
    else:
        variant = {"G": "gallery", "N": "normal", "L": "dim"}[condition]
    key = f"{scene}_{condition}_{group+1:02d}_{slot+1:02d}"
    return dict(id=key, scene=scene, condition=condition, group=f"{group+1:02d}",
                slot=f"{slot+1:02d}", variant=variant, occlusion_side=side,
                split="gallery" if condition == "G" else "query",
                anomaly_role=dict(G="reference", N="negative", A="positive").get(condition, "exclude"))


def write_csv(path, rows, fields):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def build(args):
    plan = PROTOCOL["pilot" if args.pilot else "main"]
    scenes = [f"S{i:02d}" for i in range(1, plan["scenes"]+1)]
    counts = plan["counts"]
    base = args.root / ("inbox" if args.inbox else "raw")
    if args.init:
        for scene in scenes:
            for cond in ([""] if args.inbox else counts):
                (base / scene / cond).mkdir(parents=True, exist_ok=True)
        print(f"已建 {base}，每场景按顺序采集 {counts}。放入原片后去掉 --init 再运行。")
        return

    rows, seen = [], {}
    for scene in scenes:
        queue = ordered(base / scene, sum(counts.values()), args) if args.inbox else []
        for cond, n in counts.items():
            batch = queue[:n] if args.inbox else ordered(base / scene / cond, n, args)
            queue = queue[n:]
            for i, item in enumerate(batch):
                if item["sha256"] in seen:
                    raise ValueError(f"原片重复：{seen[item['sha256']]} 与 {item['path']}，请核查并补拍。")
                seen[item["sha256"]] = item["path"]
                rows.append({**label(scene, cond, i, args.pilot), **item})
    known_paths = set(seen.values())
    for item in base.rglob("*"):
        if item.suffix.lower() in (".jpg", ".jpeg") and item.relative_to(args.root).as_posix() not in known_paths:
            raise ValueError(f"发现清单外 JPEG：{item}。请把多余原片放到采集目录外。")

    gallery = [r for r in rows if r["condition"] == "G"]
    pairs = []
    for q in rows:
        if q["condition"] == "G":
            continue
        for g in gallery:
            distance = (int(g["dhash"], 16) ^ int(q["dhash"], 16)).bit_count()
            if distance <= 5:
                pairs.append(dict(gallery_id=g["id"], query_id=q["id"], hamming=distance,
                                  gallery_path=g["path"], query_path=q["path"]))
    pairs.sort(key=lambda r: r["hamming"])
    for key in ("camera", "lens", "focal_mm", "eq35_mm", "width", "height"):
        values = {r[key] for r in rows if r[key]}
        if len(values) > 1:
            print(f"警告：{key} 有多种取值 {sorted(values)[:6]}，请检查变焦、换镜或旋转。")
        if len(values) == 0:
            print(f"提示：无 {key} 记录，需查手机设置。")
    write_csv(args.root / "qc_pairs.csv", pairs, ["gallery_id", "query_id", "hamming", "gallery_path", "query_path"])
    write_csv(args.root / "metadata.csv", rows, rows[0].keys())
    print(f"已写 {args.root / 'metadata.csv'}，共 {len(rows)} 张，图库 {len(gallery)} 张。")
    print(f"请复核 qc_pairs.csv 的 {len(pairs)} 对跨集近重复候选，以及各批次边界和站位。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="默认 datasets/main，试拍默认 datasets/pilot")
    parser.add_argument("--pilot", action="store_true", help="试拍协议，两场景各七张")
    parser.add_argument("--init", action="store_true", help="仅建空目录")
    parser.add_argument("--inbox", action="store_true", help="使用 inbox/S01/ 等目录，整场景按 G N V L A 顺序切批")
    parser.add_argument("--allow-filename", action="store_true", help="仅在缺少拍摄时间的目录按原始文件名自然排序")
    options = parser.parse_args()
    options.root = options.root or Path("datasets/pilot" if options.pilot else "datasets/main")
    try:
        build(options)
    except (OSError, ValueError) as error:
        old = options.root / "metadata.csv"
        if old.exists() and not options.init:
            old.replace(old.with_suffix(".invalid.csv"))
            print("本次校验失败，旧清单已移至 metadata.invalid.csv，修正后重新运行。")
        parser.exit(1, f"清单生成失败：{error}\n")
