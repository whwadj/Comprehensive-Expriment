"""任务 A。实拍只测几何一致性。合成已知 H 测预测四角，不拿拟合残差当真值。"""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from extract import load_rgb, local_features, sha256

SEEDS = (2026, 2027, 2028)
METHODS = ("orb", "sift")
LEVELS = (0.04, 0.10, 0.18)


def correspondences(fa, fb, method):
    a, da = fa
    b, db = fb
    norm = cv2.NORM_HAMMING if method == "orb" else cv2.NORM_L2
    matches = []
    if len(da) and len(db) >= 2:
        pairs = cv2.BFMatcher(norm).knnMatch(da, db, k=2)
        candidates = [m for m, n in pairs if m.distance < 0.75 * n.distance]
        used = set()
        for m in sorted(candidates, key=lambda p: p.distance):
            if m.trainIdx not in used:
                matches.append(m)
                used.add(m.trainIdx)
    return a[[m.queryIdx for m in matches]], b[[m.trainIdx for m in matches]]


def warp(im, level, flip):
    h, w = im.shape[:2]
    corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    offset = np.float32([[1, .1], [-.2, 1], [-.65, -.05], [.1, -.65]])
    if flip:
        offset = offset[[1, 0, 3, 2]] * np.float32([-1, 1])
    target = corners + offset * np.float32([w-1, h-1]) * level
    H = cv2.getPerspectiveTransform(corners, target)
    warped = cv2.warpPerspective(im, H, (w, h), flags=cv2.INTER_LINEAR, borderValue=(128,)*3)
    return warped, (corners, target)


def estimate(x, y, seed, truth=None):
    # 经典 OpenCV RANSAC 在一些版本使用固定内部 RNG，显式打乱输入再恢复掩码。
    order = np.random.default_rng(seed).permutation(len(x))
    cv2.setRNGSeed(seed)
    mask = np.zeros(len(x), dtype=bool)
    stat = dict(matches=len(x), inliers=0, ratio=0., residual_px=None, no_solution=1, verified=0,
                corner_px=None, success5=None if truth is None else 0)
    if len(x) < 4:
        return stat, mask
    try:
        H, m = cv2.findHomography(x[order], y[order], cv2.RANSAC, 3.0,
                                  maxIters=2000, confidence=.995)
    except cv2.error:
        return stat, mask
    if H is None or m is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        return stat, mask
    mask[order] = m.ravel().astype(bool)
    if mask.sum() < 4:
        mask[:] = False
        return stat, mask
    def error(src, dst):
        pts = np.c_[src, np.ones(len(src))] @ H.T
        if np.any(abs(pts[:, 2]) < 1e-9):
            return None
        e = np.linalg.norm(pts[:, :2]/pts[:, 2:] - dst, axis=1).mean()
        return float(e) if np.isfinite(e) else None

    residual = error(x[mask], y[mask])
    verified = int(mask.sum() >= 8 and mask.mean() >= .25 and residual is not None)
    stat.update(inliers=int(mask.sum()), ratio=mask.mean(), residual_px=residual,
                no_solution=int(residual is None), verified=verified)
    if truth is not None:
        e = error(*truth)
        stat.update(corner_px=e, success5=int(verified and e is not None and e <= 5))
    return stat, mask


def csv_out(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def summarize(data):
    for method in METHODS:
        for kind in sorted({r["kind"] for r in data}):
            subset = [r for r in data if r["method"] == method and r["kind"] == kind]
            for level in ["all"] + sorted({r["level"] for r in subset}):
                rows = [r for r in subset if level == "all" or level == r["level"]]
                out = dict(method=method, kind=kind, level=level, n_pairs=len(rows)//len(SEEDS))
                for k in ("verified", "no_solution", "ratio", "success5", "residual_px", "corner_px", "pair_ms"):
                    reduce = np.median if k.endswith("_px") else np.mean
                    values = []
                    for seed in SEEDS:
                        v = [r[k] for r in rows if r["seed"] == seed and r[k] is not None]
                        if v:
                            values.append(reduce(v))
                    out[k] = np.mean(values) if values else None
                    out[k+"_seed_sd"] = np.std(values, ddof=1) if len(values)>1 else None
                out["corner_defined_runs"] = sum(r["corner_px"] is not None for r in rows)
                yield out


def figures(folder, pictures, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch

    palette = ["#155F82", "#BC542F"]
    fig, ax = plt.subplots(figsize=(6.4, 3.7), layout="constrained")
    for method, color in zip(METHODS, palette):
        rows = [r for r in summary if r["method"] == method and r["kind"] == "synthetic"
                and r["level"] != "all"]
        xs = [float(r["level"])*100 for r in rows]
        ax.errorbar(xs, [r["success5"]*100 for r in rows],
                    yerr=[100*r["success5_seed_sd"] for r in rows], capsize=4,
                    marker="s" if method=="orb" else "o", ms=9 if method=="orb" else 5,
                    markerfacecolor="none" if method=="orb" else color, markeredgewidth=1.5,
                    linestyle="-" if method=="orb" else "--", lw=2, color=color, label=method.upper())
    ax.set(xlabel="Maximum corner offset per axis (% of side)", ylabel="Success at 5 px (%)",
           ylim=(-4,105), xticks=xs, title="Known homography   /   mean ± SD across three seeds")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(folder/"A_curve.png", dpi=240)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.7), layout="constrained")
    for row, (name, src, dst, x, y, mask, stat) in enumerate(pictures):
        left, right = axes[row]
        for ax, im in zip((left, right), (src, dst)):
            ax.imshow(im)
            ax.set_axis_off()
        left.set_title(name, loc="left", fontsize=11)
        right.set_title(f"Green inliers: {stat['inliers']} / {stat['matches']}   |   up to 60 lines",
                        loc="right", fontsize=10)
        for i in np.linspace(0, len(x)-1, min(len(x), 60), dtype=int):
            fig.add_artist(ConnectionPatch(x[i], y[i], left.transData, right.transData,
                           color="#00DE93" if mask[i] else "#FF6538", lw=.75, alpha=.76))
    fig.savefig(folder/"A_matches.png", dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/main"))
    p.add_argument("--out", type=Path, default=Path("results/main"))
    args = p.parse_args()
    cv2.setNumThreads(4)
    manifest = args.root/"metadata.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    lookup = {key:i for i, key in enumerate(ids)}
    features = {}
    for method in METHODS:
        with np.load(args.root/"cache"/f"{method}.npz") as z:
            if not np.array_equal(z["ids"], ids) or z["manifest_sha256"].item() != sha256(manifest):
                p.error("特征与清单不一致，请重新提取。")
            features[method] = [(xy[:n], d[:n]) for xy, d, n in zip(z["xy"], z["desc"], z["counts"])]
    data, pictures = [], []
    # 选每个位置组每种变体的第一张，正好对齐 G 的第一张。试拍也沿用此规则。
    selected = set()
    def run(i, j, kind, level, method, other, truth=None):
        start = perf_counter()
        x, y = correspondences(features[method][i], other, method)
        match_ms = (perf_counter()-start)*1000
        for seed in SEEDS:
            start = perf_counter()
            stat, mask = estimate(x, y, seed, truth)
            ms = (perf_counter()-start)*1000
            data.append(dict(method=method, kind=kind, level=level, scene=rows[i]["scene"],
                             group=rows[i]["group"], src=ids[i], dst=j, seed=seed,
                             **stat, pair_ms=match_ms+ms))
            if kind == "real" and level == "hard" and seed == SEEDS[0] and len(pictures) < 2:
                dst = load_rgb(args.root/rows[lookup[j]]["path"])
                pictures.append((f"{method.upper()}   {ids[i]} to {j}",
                                 load_rgb(args.root/rows[i]["path"]), dst, x, y, mask, stat))

    for j, r in enumerate(rows):
        if r["condition"] == "G":
            continue
        # A01、A03 都是胸高、从画面左侧遮挡，各取一档。
        if r["condition"] == "A" and r["slot"] not in ("01", "03"):
            continue
        i = lookup[f"{r['scene']}_G_{r['group']}_01"]
        key = i, r["variant"]
        if key in selected:
            continue
        selected.add(key)
        for method in METHODS:
            run(i, ids[j], "real", r["variant"], method, features[method][j])

    for i, r in enumerate(rows):
        if r["condition"] != "G" or r["slot"] != "01":
            continue
        im = load_rgb(args.root/r["path"])
        for level in LEVELS:
            warped, truth = warp(im, level, int(r["group"])%2 == 0)
            for method in METHODS:
                run(i, f"{ids[i]}_warp_{level}", "synthetic", str(level), method,
                    local_features(warped, method), truth)

    out = args.out
    (out/"figures").mkdir(parents=True, exist_ok=True)
    summary = list(summarize(data))
    csv_out(out/"A_pairs.csv", data)
    csv_out(out/"A_summary.csv", summary)
    figures(out/"figures", pictures, summary)
    print(f"A 评测完成，共 {len(data)} 行（含方法和三次重复），保存至 {out}。")


if __name__ == "__main__":
    main()
