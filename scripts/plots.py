"""从任务 B/C 的逐图结果和汇总表作图。--extra 增加 DINOv2 的定性分析。"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from extract import letterbox, load_rgb, sha256

LABEL = dict(orb="ORB", sift="SIFT", resnet18="ResNet18", dinov2="DINOv2",
             clip="CLIP", patchmean="Patch mean")
COLORS = ["#137A75", "#BB561B", "#4E56A4", "#A33B6D", "#1978B5", "#817016"]
INK, NOTE = "#16324B", "#455F73"
CONDITIONS = {
    "all": "All", "normal": "Normal", "mild": "V 15°", "hard": "V 35°", "dim": "Dim",
    "occlusion_light": "A1 light", "occlusion_heavy": "A2 heavy",
}
SCALE = LinearSegmentedColormap.from_list("scores", ["#F4F8FA", "#A1D9CD", "#005F61"])
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                     "axes.titlecolor": INK, "xtick.color": NOTE, "ytick.color": NOTE,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#B3C4CB"})


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=240, bbox_inches="tight", pad_inches=.16)
    plt.close(fig)


def score_grid(folder, name, methods, cols, scores, metrics, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.6 + .42 * len(methods)), layout="constrained")
    fig.suptitle(title, fontsize=14, weight="bold")
    labels = [f"{label}\nn={scores[methods[0], code]['n']}" for code, label in cols]
    for ax, (metric, header) in zip(axes, metrics):
        matrix = np.array([[float(scores[m, k][metric]) for k, _ in cols] for m in methods])
        ax.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap=SCALE)
        ax.set_xticks(range(len(cols)), labels, fontsize=8)
        ax.set_yticks(range(len(methods)), [LABEL[m] for m in methods])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(header, fontsize=11, pad=8, loc="left", weight="bold")
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if v > .77 else INK, weight="bold" if j == 0 else "normal")
    save(fig, folder, name)


def retrieval(root, folder, rows, methods, meta):
    groups = {}
    for r in rows:
        groups.setdefault(r["id"], {})[r["method"]] = r
    # 同一图跨方法比较。先按命中数分组，再按平均 AP 和 ID 排序取下中位。
    hits = {q: sum(int(r["r1"]) for r in group.values()) for q, group in groups.items()}
    order = sorted(groups, key=lambda q: (np.mean([float(r["ap"]) for r in groups[q].values()]), q))
    max_hits = max(hits.values())
    best = [q for q in order if hits[q] == max_hits]
    mixed = [q for q in order if 0 < hits[q] < len(methods)]
    misses = mixed or [q for q in order if hits[q] < len(methods)]
    first = best[(len(best)-1)//2] if max_hits else order[-1]
    second = misses[(len(misses)-1)//2] if misses else order[0]
    a = "Most top-1 hits, median query by AP" if max_hits else "No top-1 hits, highest mean AP"
    b = ("Mixed top-1 outcomes, median query by AP" if mixed else
         "All methods missed, median query by AP" if misses else "No top-1 misses, lowest mean AP")
    k = min(5, sum(r["condition"] == "G" for r in meta.values()))
    for name, q, rule in [("B_hit", first, a), ("B_miss", second, b)]:
        fig = plt.figure(figsize=(3.8 + 1.52*k, 1.14*len(methods) + 1.08))
        grid = fig.add_gridspec(len(methods), k+2, width_ratios=[1.42, 1, *([1]*k)],
                                hspace=.10, wspace=.09, top=1-.87/fig.get_figheight(),
                                bottom=.035, left=.02, right=.98)
        fig.suptitle(f"Top-{k} retrieval    /    {rule}", fontsize=13, weight="bold", y=.99)
        ax = fig.add_subplot(grid[:, 0])
        ax.imshow(load_rgb(root / meta[q]["path"]))
        variant = meta[q]["variant"]
        ax.set_title(f"Query   {q}\n{CONDITIONS.get(variant, variant)}", fontsize=9, weight="bold")
        ax.set_axis_off()
        for i, m in enumerate(methods):
            item = groups[q][m]
            ax = fig.add_subplot(grid[i, 1])
            ax.set_axis_off()
            ax.text(.5, .62, LABEL[m], ha="center", weight="bold")
            note = "\nAll scores tied" if item["no_evidence"] == "1" else ""
            ax.text(.5, .42, f"AP {float(item['ap']):.3f}{note}", va="top", ha="center", fontsize=8)
            for j in range(k):
                key = item[f"top{j+1}"]
                ok = meta[key]["scene"] == meta[q]["scene"]
                ax = fig.add_subplot(grid[i, j+2])
                ax.imshow(load_rgb(root / meta[key]["path"]))
                ax.set_axis_off()
                if i == 0:
                    ax.set_title(f"Rank {j+1}", fontsize=9)
                ax.text(.03, .04, ("Hit  " if ok else "Miss  ") + key, transform=ax.transAxes, fontsize=7,
                        color="white", va="bottom", bbox=dict(fc="#00695C" if ok else "#AA451C", ec="none", pad=2))
        print(f"{name}: {q}    {rule}")
        save(fig, folder, name)


def efficiency(folder, timing, b, c):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    fig.subplots_adjust(wspace=.25, left=.08, right=.98, bottom=.17, top=.78)
    for ax, label, key, metric, scores, pool in (
            (axes[0], "Retrieval", "b_ms", "map", b, "all"),
            (axes[1], "Anomaly detection", "c_ms", "auroc", c, "macro")):
        for row in timing:
            m = row["method"]
            i = list(LABEL).index(m)
            ax.scatter(float(row[key]), float(scores[m, pool][metric]), label=LABEL[m],
                       s=75, marker="os^DPX"[i], color=COLORS[i], edgecolors="white", linewidths=.6)
        ax.set_xscale("log")
        ax.set_ylim(-.04, 1.04)
        ax.margins(x=.12)
        ax.set_axisbelow(True)
        ax.grid(color="#D7E2E8", lw=.6)
        ax.set_title(label, loc="left", weight="bold", fontsize=11)
        ax.set_xlabel("Mean CPU time per query with cached features (ms)")
        ax.set_ylabel("mAP" if metric == "map" else "Macro AUROC")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(timing), frameon=False)
    save(fig, folder, "BC_efficiency")


def extra(root, folder, meta, rows):
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits
    items = {r["id"]: r for r in rows if r["method"] == "dinov2"}
    if not items:
        raise ValueError("--extra 需先在 evaluate.py 的 --methods 中包含 dinov2。")
    with np.load(root / "cache" / "dinov2.npz") as z:
        if list(z["ids"]) != list(meta) or z["manifest_sha256"].item() != sha256(root / "metadata.csv"):
            raise ValueError("DINOv2 缓存与清单不一致。")
        features, patches, masks = z["features"], z["patches"], z["patchmask"]
    perplexity = min(30, (len(meta)-1)//3)
    with threadpool_limits(limits=1):
        xy = TSNE(perplexity=perplexity, random_state=2026, init="pca",
                  learning_rate="auto").fit_transform(features)
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    scenes = np.array([r["scene"] for r in meta.values()])
    for i, s in enumerate(np.unique(scenes)):
        ax.scatter(*xy[scenes == s].T, s=28, alpha=.8, color=COLORS[i], label=s, linewidths=0)
    ax.set_title(f"DINOv2 CLS   /   t-SNE by scene    (n={len(meta)}, perplexity={perplexity}, seed=2026)",
                 fontsize=11, weight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
    ax.set_axis_off()
    save(fig, folder, "DINO_tsne")

    # 与几何评测一致，首组 A01、A03 各自配对 N。试拍只有 A01。
    examples = []
    for slot in ("01", "03"):
        matches = [q for q in items if items[q]["label"] == "1" and meta[q]["slot"] == slot]
        if matches:
            anomaly = min(matches)
            examples.extend([anomaly.replace("_A_", "_N_"), anomaly])
    index = {q: i for i, q in enumerate(meta)}
    fig, axes = plt.subplots(len(examples), 3, figsize=(9.5, 3.1*len(examples)), layout="constrained")
    maps = []
    for row, q in zip(axes, examples):
        ref = items[q]["ref1"]
        i, j = index[q], index[ref]
        x, y = patches[i, masks[i]].astype("f"), patches[j, masks[j]].astype("f")
        x /= np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)
        y /= np.linalg.norm(y, axis=1, keepdims=True).clip(min=1e-8)
        score = np.full(256, np.nan)
        score[masks[i]] = 1 - np.clip(x @ y.T, -1, 1).max(axis=1)
        variant = meta[q]["variant"]
        titles = ["Nearest G", CONDITIONS.get(variant, variant), "Patch dissimilarity"]
        for ax, key, label in zip(row, [ref, q, q], titles):
            canvas = letterbox(load_rgb(root / meta[key]["path"]))[0]
            ax.imshow(canvas)
            ax.set_title(f"{label}    {key}" if ax != row[2] else label, fontsize=9)
            ax.set_axis_off()
        maps.append(score.reshape(16, 16))
    # 全部样本共用色标。
    upper = max(.1, np.ceil(np.nanmax(maps) * 10) / 10)
    for ax, score in zip(axes[:, 2], maps):
        heat = ax.imshow(score, cmap="inferno", interpolation="nearest", alpha=.82,
                         extent=(-.5, 223.5, 223.5, -.5), vmin=0, vmax=upper)
    fig.colorbar(heat, ax=axes[:, 2], shrink=.72, label="1 − maximum cosine similarity")
    fig.suptitle("DINOv2   /   Matched normal and occluded views", fontsize=13, weight="bold")
    save(fig, folder, "C_patch")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=Path("datasets/main"), type=Path)
    p.add_argument("--out", default=Path("results/main"), type=Path)
    p.add_argument("--extra", action="store_true", help="额外绘制 DINOv2 嵌入与 patch 差异")
    args = p.parse_args()
    root, out = args.root, args.out
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    meta = {r["id"]: r for r in table(root / "metadata.csv")}
    timing = table(out / "BC_timing.csv")
    methods = [r["method"] for r in timing]
    b = {(r["method"], r["value"]): r for r in table(out / "B_summary.csv") if r["scope"] in ("all", "variant")}
    c = {(r["method"], r["scene"]): r for r in table(out / "C_summary.csv")}
    conds = [(v, title) for v, title in CONDITIONS.items() if (methods[0], v) in b]
    conds.extend((v, v) for m, v in b if m == methods[0] and v not in CONDITIONS)
    scenes = [("macro", "Macro")] + [(s, s) for s in sorted({r["scene"] for r in meta.values()})]
    score_grid(folder, "B_conditions", methods, conds, b, [("r1", "Recall@1"), ("map", "mAP")],
               "Retrieval by observation condition")
    score_grid(folder, "C_scenes", methods, scenes, c, [("auroc", "AUROC"), ("f1", "F1")],
               "Anomaly detection by scene")
    efficiency(folder, timing, b, c)
    retrieval(root, folder, table(out / "B_queries.csv"), methods, meta)
    if args.extra:
        extra(root, folder, meta, table(out / "C_queries.csv"))
    print(f"已保存图像到 {folder}")


if __name__ == "__main__":
    main()
