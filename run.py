"""运行入口。例：python run.py pilot index；python run.py main run。"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

base = Path(__file__).resolve().parent
os.chdir(base)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("plan", choices=["pilot", "main"])
p.add_argument("step", choices=["init", "index", "run", "refresh", "extra", "occlusion"])
p.add_argument("--root", type=Path, help="数据集目录，默认 datasets/计划名")
p.add_argument("--out", type=Path, help="结果目录，默认 results/计划名，附加实验独立")
p.add_argument("--raw", action="store_true", help="按场景和条件分目录，默认每景一个 inbox")
p.add_argument("--allow-filename", action="store_true", help="仅 EXIF 缺失时启用")
p.add_argument("--online", action="store_true", help="允许下载本机缺失的权重")
args = p.parse_args()
root = args.root or Path("datasets")/args.plan
suffix = {"extra": "_extra", "occlusion": "_occlusion"}.get(args.step, "")
out = args.out or Path("results")/(args.plan + suffix)
if args.step == "occlusion" and (args.plan != "main" or root.resolve() != (base/"datasets/main").resolve()):
    p.error("遮挡对照使用正式数据集与 results/main 的既有结果。")
out.mkdir(parents=True, exist_ok=True)
# 只影响当前调用的子进程。其他电脑或虚拟环境可用 EXPERIMENT_PYTHON 覆盖。
e1 = Path(r"D:\miniconda\envs\e1\python.exe")
use_e1 = e1.exists() and (base/".runtime"/"cv2").exists()
python = os.getenv("EXPERIMENT_PYTHON", str(e1) if use_e1 else sys.executable)
env = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="2026", MPLBACKEND="Agg",
           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
if use_e1 and "EXPERIMENT_PYTHON" not in env:
    env["PYTHONPATH"] = str(base/".runtime")
if not args.online:
    env["HF_HUB_OFFLINE"] = "1"


def execute(*cmd):
    argv = [python, *map(str, cmd)]
    print(">", subprocess.list2cmdline(argv), flush=True)
    start = time.perf_counter()
    r = subprocess.run(argv, env=env)
    log = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), argv=argv, exit=r.returncode,
               seconds=round(time.perf_counter()-start, 3))
    with (out/"commands.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(log, ensure_ascii=False)+"\n")
    if r.returncode:
        raise SystemExit(r.returncode)


if args.step in ("init", "index"):
    opts = (["--pilot"] if args.plan=="pilot" else []) + ([] if args.raw else ["--inbox"])
    if args.step=="init":
        opts.append("--init")
    if args.allow_filename:
        opts.append("--allow-filename")
    execute("scripts/metadata.py", "--root", root, *opts)
    if args.step=="index":
        execute("utils/contact.py", root)
elif args.step == "occlusion":
    execute("scripts/occlusion.py", "--out", out)
else:
    if not (root/"metadata.csv").is_file():
        p.error(f"找不到 {root/'metadata.csv'}，请先运行 index。")
    import csv
    with (root/"metadata.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
        if len(rows) != (14 if args.plan=="pilot" else 500):
            p.error("清单数量与试拍/正式协议不符。")
    plan = json.loads((base/"configs/capture.json").read_text(encoding="utf-8"))[args.plan]
    for row in rows:
        if row["condition"] == "A":
            expected = plan["occlusions"][int(row["slot"]) - 1]
            if row["variant"] != expected["variant"] or row.get("occlusion_side") != expected["side"]:
                p.error(f"{row['id']} 与全遮挡协议不符。请核对原片及遮挡顺序后重新执行 index 和 run。")
    def geometry_keys():
        # 避免修改清单或局部特征后把旧几何表拼入新草稿。
        files = [root/"metadata.csv", base/"scripts/geometry.py", base/"scripts/extract.py",
                 root/"cache/orb.json", root/"cache/sift.json", out/"A_summary.csv"]
        return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}

    check = out/"geometry_inputs.json"
    if args.step=="refresh" and (not check.exists() or geometry_keys()!=json.loads(check.read_text())):
        p.error("未找到匹配的几何评测记录，请先用相同的 --root 和 --out 执行 run。")
    if args.step=="run":
        with (out/"environment.txt").open("w",encoding="utf-8") as f:
            f.write(f"{platform.platform()} | {platform.processor()}\n{python}\n")
            f.write("OMP, OpenBLAS, MKL threads = 1 | PYTHONHASHSEED = 2026\n")
            if shutil.which("nvidia-smi"):
                f.write(subprocess.getoutput("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv")+"\n")
            f.write(subprocess.check_output([python,"-m","pip","freeze"],env=env,encoding="utf-8"))
        execute("scripts/extract.py", "--root", root, *([] if args.online else ["--offline"]))
        execute("scripts/geometry.py", "--root", root, "--out", out)
        check.write_text(json.dumps(geometry_keys(),indent=2), encoding="utf-8")
    opts = ["--root",root,"--out",out]
    more = args.step=="extra"
    methods = ["orb","sift","resnet18","dinov2","clip"] + (["patchmean"] if more else [])
    execute("scripts/evaluate.py", *opts, "--methods", *methods)
    make_report = args.plan=="main" and not more
    execute("utils/summary.py", out, *([root] if make_report else []))
    execute("scripts/plots.py", *opts, *(["--extra"] if more else []))
