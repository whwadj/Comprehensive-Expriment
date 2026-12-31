"""分组校准与局部异常分数图。使用本次任务 C 的实际评分。"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from extract import letterbox, load_rgb, sha256

INK = "#17354C"
C = ["#516C91", "#00786F", "#C3511F"]
DINO = ["dinov2", "patchmean", "patch_top10"]


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def primary(rows):
    return [r for r in rows if r["protocol"] == "N16" and r["percentile"] == "95"]


def performance(out):
    summary = primary(records(out / "summary.csv"))
    index = {(x["method"], x["scene"]): x for x in summary}
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.95), gridspec_kw={"width_ratios": [1, 1.42]})
    fig.subplots_adjust(left=.06, right=.99, top=.82, bottom=.23, wspace=.18)
    for ax, title in zip((a, b), ["正常误报与分档检出", "各场景的遮挡检出率"]):
        ax.set_title(title, loc="left", fontsize=13, pad=14, weight="bold")
        ax.set_ylim(0, 113)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", color="#DCE4EA", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    for j, method in enumerate(DINO):
        p = index[method, "macro"]
        sets = [[p[k] for k in ("fpr", "tpr_light", "tpr_heavy")],
                [index[method, "S0" + str(i)]["tpr"] for i in range(1, 6)]]
        for ax, values in zip((a, b), sets):
            bars = ax.bar(np.arange(len(values)) + (j-1)*.27, [100*float(v) for v in values],
                          width=.24, color=C[j])
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=9)
    a.set_xticks(range(3), ["N 误报", "A1 轻度", "A2 重度"])
    b.set_xticks(range(5), ["S01", "S02", "S03", "S04", "S05"])
    fig.legend(a.containers, ["CLS 全局向量", "有效图像块均值", "局部匹配（差异最高的 10%）"],
               loc="lower center", frameon=False, ncol=3, handlelength=1.3, borderaxespad=.8)
    fig.savefig(out / "figures/C_calibration.png", dpi=300, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def cases(root, out):
    rows = {r["id"]: r for r in primary(records(out / "queries.csv")) if r["method"] == "patch_top10"}
    meta = {r["id"]: r for r in records(root / "metadata.csv")}
    with np.load(out / "patch_maps.npz") as z:
        maps = dict(zip(z["ids"], z["maps"]))
    # 前两组沿用报告第 12 页的样例。第三组展示同种方法漏检的反例。
    samples = ["S01_A_01_01", "S01_A_01_03", "S05_A_03_03"]
    fig, axes = plt.subplots(3, 4, figsize=(10.8, 7.2))
    fig.subplots_adjust(left=.015, right=.985, bottom=.115, top=.92, wspace=.055, hspace=.32)
    upper = np.ceil(max(np.nanmax(maps[key]) for q in samples
                        for key in (q, q.replace("_A_", "_N_"))) * 10) / 10
    for row, q in zip(axes, samples):
        for col, key in enumerate([q.replace("_A_", "_N_"), q]):
            img, grid = row[col*2:col*2+2]
            path = root / meta[key]["path"]
            if sha256(path) != meta[key]["sha256"]:
                raise ValueError(key)
            canvas, mask = letterbox(load_rgb(path))
            valid = mask.reshape(16, 16)
            np.testing.assert_array_equal(valid, np.isfinite(maps[key]))
            y, x = np.where(valid)
            ys, xs = slice(y.min(), y.max()+1), slice(x.min(), x.max()+1)
            img.imshow(canvas[ys.start*14:ys.stop*14, xs.start*14:xs.stop*14])
            heat = grid.imshow(maps[key][ys, xs], interpolation="nearest", cmap="inferno", vmin=0, vmax=upper)
            r = rows[key]
            mark = ">" if r["pred"] == "1" else "≤"
            img.set_title(key, fontsize=10, weight="bold")
            grid.set_title(f"{float(r['score']):.4f} {mark} {float(r['threshold']):.4f}", fontsize=10)
            for ax in (img, grid):
                ax.set_axis_off()
    bar = fig.colorbar(heat, cax=fig.add_axes([.29, .062, .42, .018]), orientation="horizontal")
    bar.set_label("图像块差异（1 − 最大余弦相似度）")
    fig.savefig(out / "figures/C_local_cases.png", dpi=300, bbox_inches="tight", pad_inches=.1)
    plt.close(fig)


def render(root, out):
    (out / "figures").mkdir(exist_ok=True)
    font = Path("C:/Windows/Fonts/msyh.ttc")
    name = font_manager.FontProperties(fname=font).get_name() if font.exists() else "Noto Sans CJK SC"
    with plt.rc_context({"font.family": name, "text.color": INK, "axes.titlecolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK}):
        performance(out)
        cases(root, out)
