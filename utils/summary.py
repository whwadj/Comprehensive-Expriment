"""统计五个场景之间的波动，输出配对条件差值；与 RANSAC 种子波动分开。"""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
import sys
import json

out = Path(sys.argv[1])


def load(key):
    with (out/f"{key}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


stats = defaultdict(lambda: defaultdict(list))
b = load("B_queries")
lookup = {(r["method"], r["id"]): r for r in b}
for r in b:
    m, s = r["method"], r["scene"]
    for name in ("r1", "ap"):
        value = float(r[name])
        stats[m, "B_all", name][s].append(value)
        if r["condition"] == "N":
            continue
        key = (m, r["id"].replace("_"+r["condition"]+"_", "_N_"))
        # pilot 只有一张 N，不存在的配对跳过。
        if key in lookup:
            stats[m, "B_"+r["variant"]+"_minus_N", name][s].append(value-float(lookup[key][name]))
for r in load("C_summary"):
    if r["scene"] != "macro":
        for metric in ("auroc", "f1"):
            stats[r["method"], "C_all", metric][r["scene"]].append(float(r[metric]))
for r in load("C_queries"):
    if r["label"] == "1":
        stats[r["method"], "C_"+r["variant"], "TPR"][r["scene"]].append(int(r["pred"]))
    else:
        stats[r["method"], "C_normal", "FPR"][r["scene"]].append(int(r["pred"]))
with (out/"scene_stats.csv").open("w", newline="", encoding="utf-8") as f:
    scenes = sorted({r["scene"] for r in b})
    writer = csv.writer(f)
    writer.writerow(["method","subset","metric","n_scenes","mean","sd_scenes","negative_scenes",*scenes])
    for key, groups in stats.items():
        v = [mean(groups[s]) for s in scenes if groups[s]]
        writer.writerow([*key,len(v),mean(v),stdev(v) if len(v)>1 else "",
                         sum(x<0 for x in v) if "minus_N" in key[1] else "",
                         *(mean(groups[s]) if groups[s] else "" for s in scenes)])


def table(header, values):
    lines = [header, ["---"] * len(header), *values]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def number(v):
    return f"{float(v):.3f}" if v != "" else "缺测"


def draft(root):
    template = Path(__file__).resolve().parents[1]/"report.md"
    a = {(r["method"],r["kind"]):r for r in load("A_summary") if r["level"]=="all"}
    b_all = [r for r in load("B_summary") if r["scope"]=="all"]
    c = {r["method"]:r for r in load("C_summary") if r["scene"]=="macro"}
    t = {r["method"]:r for r in load("BC_timing")}
    aa, bc, res, occlusion = [], [], [], []
    rates = {(r["method"], r["subset"]): r["mean"] for r in load("scene_stats")
             if r["metric"] in ("TPR", "FPR")}
    for r in b_all:
        m = r["method"]
        if (m,"real") in a:
            real, syn = a[m,"real"], a[m,"synthetic"]
            aa.append([m, number(real["ratio"]), number(real["verified"]), number(real["residual_px"]),
                       number(syn["success5"])+" ± "+number(syn["success5_seed_sd"]),
                       number(syn["corner_px"]), syn["corner_defined_runs"]+"/"+str(3*int(syn["n_pairs"]))])
        bc.append([m, *[number(r[key]) for key in ("r1","r5","r10","map","no_evidence")],
                   number(c[m]["auroc"]), number(c[m]["f1"])])
        occlusion.append([m, *[number(rates[m, subset]) for subset in
                               ("C_normal", "C_occlusion_light", "C_occlusion_heavy")]])
        log = json.loads((root/"cache"/(m+".json")).read_text(encoding="utf-8"))
        res.append([m,str(log["batch_size"]),number(log["ms_per_image"]),
                    number(log["rss_peak_mib"]),number(log["gpu_peak_mib"]),
                    number(t[m]["b_ms"]),number(t[m]["c_ms"])])
    text = template.read_text(encoding="utf-8")
    text = text.replace("<!-- A_TABLE -->",table(["方法","实拍内点率","实拍验证率","残差 px",
                        "合成成功率 ± SD","角点误差 px","有效预测 / 次"],aa))
    text = text.replace("<!-- BC_TABLE -->",table(["方法","R@1","R@5","R@10","mAP","无证据率",
                        "宏 AUROC","宏 F1"],bc))
    text = text.replace("<!-- OCCLUSION_TABLE -->", table(
        ["方法", "N 误报率", "A1 轻度检出率", "A2 重度检出率"], occlusion))
    text = text.replace("<!-- RESOURCE_TABLE -->",table(["方法","批量","提取 ms/图","RSS MiB",
                        "GPU 分配 MiB","B ms/次","C ms/次"],res))
    (out/"report_draft.md").write_text(text,encoding="utf-8")


if len(sys.argv)>2 and (out/"A_summary.csv").is_file():
    draft(Path(sys.argv[2]))
