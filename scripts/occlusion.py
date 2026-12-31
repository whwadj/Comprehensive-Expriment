"""任务 C 遮挡对照。先运行 python run.py main extra，再运行 python run.py main occlusion。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evaluate import METHODS, anomaly
from extract import sha256

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "datasets/main"
MAIN = BASE / "results/main"
EXTRA = BASE / "results/main_extra"
LOCAL = "patch_top10"
DINO = ["dinov2", "patchmean", LOCAL]
ALL = [*METHODS, "patchmean", LOCAL]
VARIANTS = ["normal", "occlusion_light", "occlusion_heavy"]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def unit(x):
    x = x.astype(np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("无效特征")
    return x / norm


def patch_dist(q, bank):
    # 每个查询块可以在同景的任一参考图中匹配，不要求图像对齐。
    return 1.0 - np.clip((q @ bank.T).max(axis=1), -1, 1)


def top_tenth(d):
    k = (len(d) + 9) // 10
    return float(np.partition(d, -k)[-k:].mean(dtype=np.float64))


def dino_scores(rows, scenes, groups, conditions, out):
    path = ROOT / "cache/dinov2.npz"
    info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if sha256(path) != info["npz_sha256"]:
        raise ValueError("DINOv2 特征文件校验失败")
    with np.load(path) as data:
        if (data["manifest_sha256"].item() != sha256(ROOT / "metadata.csv")
                or data["ids"].tolist() != [r["id"] for r in rows]):
            raise ValueError("特征与清单不匹配")
        patches, masks = data["patches"], data["patchmask"]
        features = dict(dinov2=unit(data["features"]), patchmean=unit(data["patchmean"]))
    maps = np.full(masks.shape, np.nan, np.float32)
    scores = {m: {} for m in DINO}
    cal = []
    for scene in np.unique(scenes):
        g = np.flatnonzero((scenes == scene) & (conditions == "G"))
        test = np.flatnonzero((scenes == scene) & np.isin(conditions, ["N", "A"]))
        if len(g) != 30 or len(test) != 40:
            raise ValueError(scene)
        blocks = {i: unit(patches[i, masks[i]]) for i in np.r_[g, test]}
        bank = np.concatenate([blocks[i] for i in g])
        for i in test:
            d = patch_dist(blocks[i], bank)
            maps[i, masks[i]] = d
            scores[LOCAL][i] = top_tenth(d)
            for m, x in features.items():
                scores[m][i] = anomaly(x[g] @ x[i])
        for i in g:
            # 每张 G 都只作一次伪查询。G24 排除同组，G29 仅排除自身。
            for protocol, ref in [("G24", g[groups[g] != groups[i]]), ("G29", g[g != i])]:
                if len(ref) != int(protocol[1:]):
                    raise ValueError(rows[i]["id"])
                d = patch_dist(blocks[i], np.concatenate([blocks[j] for j in ref]))
                values = {LOCAL: top_tenth(d)}
                values.update({m: anomaly(x[ref] @ x[i]) for m, x in features.items()})
                for m, score in values.items():
                    cal.append(dict(method=m, protocol=protocol, scene=scene,
                                    id=rows[i]["id"], score=score, n_ref=len(ref)))
    kept = np.flatnonzero(np.isin(conditions, ["N", "A"]))
    np.savez_compressed(out / "patch_maps.npz", ids=[rows[i]["id"] for i in kept],
                        maps=maps[kept].reshape(-1, 16, 16))
    write(out / "gallery_calibration.csv", cal)
    return scores, cal


def metrics(score, pred, label):
    normal, light, heavy = [label == k for k in range(3)]
    pos = ~normal
    tp1, tp2 = int(pred[light].sum()), int(pred[heavy].sum())
    tp, fp = tp1 + tp2, int(pred[normal].sum())
    tn, fn = int(normal.sum()) - fp, int(pos.sum()) - tp
    delta = score[pos, None] - score[normal]
    auc = np.mean(delta > 0) + .5 * np.mean(delta == 0)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, tp_light=tp1, tp_heavy=tp2,
                fpr=fp / (fp + tn), tpr_light=tp1 / light.sum(), tpr_heavy=tp2 / heavy.sum(),
                tpr=tp / (tp + fn), auroc=auc, f1=2 * tp / (2 * tp + fp + fn))


def main(out):
    sources = [ROOT / "metadata.csv", ROOT / "cache/dinov2.npz", MAIN / "C_queries.csv",
               MAIN / "C_summary.csv", EXTRA / "C_queries.csv", EXTRA / "C_summary.csv",
               EXTRA / "B_summary.csv", Path(__file__), BASE / "scripts/evaluate.py",
               BASE / "scripts/occlusion_plots.py", BASE / "scripts/extract.py"]
    if not (EXTRA / "C_queries.csv").exists():
        raise FileNotFoundError("请先运行 python run.py main extra")
    out.mkdir(parents=True, exist_ok=True)
    meta = read(ROOT / "metadata.csv")
    def column(k):
        return np.array([r[k] for r in meta])
    scenes, groups, cond = map(column, ["scene", "group", "condition"])
    ids = column("id")
    if len(set(ids)) != 500 or len(set(scenes)) != 5:
        raise ValueError("需使用正式五景清单")
    baseline = read(MAIN / "C_queries.csv")
    extra = read(EXTRA / "C_queries.csv")
    if [r for r in extra if r["method"] in METHODS] != baseline:
        raise ValueError("附加实验与主线的逐图结果不一致")
    raw = {(r["method"], r["id"]): r for r in extra}
    if len(raw) != len(extra) or len(raw) != 1200:
        raise ValueError("逐图结果重复或缺行")
    official = {(r["method"], r["scene"]): r for r in read(EXTRA / "C_summary.csv")}
    scores, cal = dino_scores(meta, scenes, groups, cond, out)
    predictions, thresholds, summary = [], [], []
    for method in ALL:
        configs = [("G24", 95)] + ([("G29", 95)] if method in DINO else [])
        configs += [("N16", p) for p in [95, 90, 85, 80]]
        for protocol, pct in configs:
            by_scene = []
            for scene in np.unique(scenes):
                indices = np.flatnonzero((scenes == scene) & np.isin(cond, ["N", "A"]))
                names, gr = ids[indices], groups[indices]
                label = np.array([VARIANTS.index(meta[i]["variant"]) for i in indices])
                if np.bincount(label).tolist() != [20, 10, 10]:
                    raise ValueError(scene)
                if method != LOCAL:
                    src = [raw[method, name] for name in names]
                    if any(r["variant"] != VARIANTS[v] or r["scene"] != scene for r, v in zip(src, label)):
                        raise ValueError("逐图标签与清单不符")
                    a = np.array([float(r["score"]) for r in src])
                    if method in DINO:
                        np.testing.assert_allclose(a, [scores[method][i] for i in indices], atol=1e-6)
                else:
                    a = np.array([scores[LOCAL][i] for i in indices])
                tau = np.full(len(a), np.nan)
                config = dict(method=method, protocol=protocol, percentile=pct, scene=scene)
                for fold in np.unique(gr) if protocol == "N16" else ["all"]:
                    if protocol == "N16":
                        # 留出组的 N 和 A 一起测试；其它四组仅 N 参与校准。
                        held = gr == fold
                        learn = (~held) & (label == 0)
                        if learn.sum() != 16 or held.sum() != 8:
                            raise ValueError((scene, fold))
                        value = np.quantile(a[learn], pct / 100, method="higher")
                        tau[held] = value
                        n_cal = 16
                    else:
                        n_cal = 30
                        if method in DINO:
                            gallery = [r["score"] for r in cal if r["method"] == method
                                       and r["scene"] == scene and r["protocol"] == protocol]
                            if len(gallery) != n_cal:
                                raise ValueError(config)
                            value = np.quantile(gallery, pct / 100, method="higher")
                        if method != LOCAL and protocol == "G24":
                            orig = np.array([float(r["threshold"]) for r in src])
                            if method in DINO:
                                np.testing.assert_allclose(orig, value, atol=1e-6)
                            value = orig[0]
                            np.testing.assert_array_equal(orig, value)
                        tau[:] = value
                    thresholds.append(dict(**config, held_group=fold, n_cal=n_cal, threshold=value))
                if not np.isfinite(a + tau).all():
                    raise ValueError(config)
                pred = a > tau
                for i, v, val, t, p in zip(indices, label, a, tau, pred):
                    predictions.append(dict(**config, id=ids[i], group=groups[i], variant=VARIANTS[v],
                                            score=val, threshold=t, pred=int(p)))
                stats = metrics(a, pred, label)
                if method != LOCAL and protocol == "G24":
                    np.testing.assert_array_equal(pred, [int(r["pred"]) for r in src])
                    for key in ["tp", "fp", "fn", "tn", "auroc", "f1"]:
                        np.testing.assert_allclose(stats[key], float(official[method, scene][key]))
                by_scene.append(dict(**config, **stats))
            summary.extend(by_scene)
            # 计数求和，比率逐景等权。AUROC 始终按同景原始分数计算。
            total = {k: (sum if k in ("tp","fp","fn","tn","tp_light","tp_heavy") else np.mean)(
                [row[k] for row in by_scene]) for k in stats}
            summary.append(dict(method=method, protocol=protocol, percentile=pct, scene="macro", **total))
            if pct == 95:
                print(method, protocol, "FP/A1/A2", total["fp"], total["tp_light"], total["tp_heavy"],
                      "AUROC %.4f F1 %.4f" % (total["auroc"], total["f1"]))
    write(out / "queries.csv", predictions)
    write(out / "thresholds.csv", thresholds)
    write(out / "summary.csv", summary)
    (out / "inputs.json").write_text(json.dumps(
        {p.resolve().relative_to(BASE).as_posix(): sha256(p) for p in sources}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "results/main_occlusion")
    output = parser.parse_args().out
    main(output)
    from occlusion_plots import render
    render(ROOT, output)
